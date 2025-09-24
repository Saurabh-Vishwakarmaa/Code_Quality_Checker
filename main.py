import subprocess, tempfile, pathlib, re, os, json, time, logging,yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")

# === Helpers ===
def safe_filename(name: str) -> str:
    import re
    return re.sub(r'[^A-Za-z0-9._-]', '_', name)

def ollama_run(model: str, prompt: str, timeout: int = 300) -> str:
    """Query Ollama model with UTF-8 safe decoding and caching"""
    CACHE_DIR = pathlib.Path(".cache")
    CACHE_DIR.mkdir(exist_ok=True)

    fname = CACHE_DIR / f"{safe_filename(model)}_{abs(hash(prompt))}.txt"
    if fname.exists():
        return fname.read_text(encoding="utf-8")

    try:
        logging.info(f"Running model: {model}  (prompt len={len(prompt)})")
        res = subprocess.run(
            ["ollama", "run", model],
            input=prompt,
            text=True,
            capture_output=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace"
        )
        out = (res.stdout or res.stderr).strip()
        fname.write_text(out, encoding="utf-8")
        return out
    except subprocess.TimeoutExpired:
        return f"```python\n# ERROR: Timeout after {timeout}s running {model}\n```"
    except Exception as e:
        return f"```python\n# ERROR: {e}\n```"

def extract_code(raw: str) -> str:
    m = re.search(r"```python(.*?)```", raw, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else raw.strip()

def run_tests(code: str, tests: str) -> tuple[float,str]:
    with tempfile.TemporaryDirectory() as tmp:
        pathlib.Path(tmp, "solution.py").write_text(code, encoding="utf-8")
        pathlib.Path(tmp, "tests.py").write_text(tests, encoding="utf-8")
        try:
            res = subprocess.run(
                [os.sys.executable, "-m", "pytest", "-q", "tests.py"],
                cwd=tmp, text=True, capture_output=True, timeout=10
            )
            out = res.stdout + res.stderr
            passed = re.search(r"(\d+)\s+passed", out)
            failed = re.search(r"(\d+)\s+failed", out)
            p = int(passed.group(1)) if passed else 0
            f = int(failed.group(1)) if failed else 0
            score = p / (p + f) if (p + f) > 0 else 0.0
            return score, out
        except subprocess.TimeoutExpired:
            return 0.0, "Timeout running tests"


# === File Loader ===
def load_user_prompt() -> str:
    """Reads contents of myfile.txt as user instructions."""
    try:
        return pathlib.Path("myfile.txt").read_text(encoding="utf-8")
    except FileNotFoundError:
        logging.warning("⚠️ myfile.txt not found, using empty prompt")
        return ""


# === Parsing Helpers ===
def parse_planner_output(raw_text: str) -> dict:
    """Tries multiple strategies to parse planner output into structured tasks."""
    # 1. Try JSON directly
    try:
        return json.loads(raw_text)
    except Exception:
        pass

    # 2. Try extracting JSON substring
    match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            pass

    # 3. Try YAML
    try:
        
        return yaml.safe_load(raw_text)
    except Exception:
        pass

    # 4. Fallback: treat as raw text task
    return {"tasks": [{"type": "code", "instruction": raw_text.strip()}]}


# === Roles ===
def planner(max_retries=2) -> dict:
    """Runs the planner model with retries and robust parsing."""
    user_prompt = load_user_prompt()

    base_prompt = f"""
You are a task planner. 
Decompose the following instructions into subtasks.
Preferred output format is JSON with this schema:
{{
  "tasks": [
    {{"type": "code", "instruction": "<natural language task>"}},
    {{"type": "test", "instruction": "<test description>"}}
  ]
}}

If you cannot produce valid JSON, you may return YAML or a plain list.
Never refuse to output something.

---
Instructions from user:
{user_prompt}
"""

    for attempt in range(max_retries + 1):
        logging.info("Asking planner to decompose prompt...")
        raw_output = ollama_run("gpt-oss:20b", base_prompt)
        parsed = parse_planner_output(raw_output)

        if parsed and "tasks" in parsed:
            logging.info(f"✅ Planner succeeded on attempt {attempt+1}")
            return parsed

        logging.warning(f"Planner did not return structured tasks on attempt {attempt+1}")

    # Final fallback
    logging.error("❌ Planner completely failed, falling back to single code task")
    return {"tasks": [{"type": "code", "instruction": load_user_prompt()}]}


def testcase_gen(task: str, test_spec: str) -> str:
    prompt = f"""You are the testcase generator.
Task: {task}
Test specification: {test_spec}
Write STRICT pytest unit tests.
Do not explain. 
Output ONLY in a ```python fenced block."""
    return ollama_run("CognitiveComputations/dolphin-llama3.1:8b", prompt)

def solver(task: str, plan: dict, tests: str) -> str:
    prompt = f"""You are the solver.
Task: {task}
Plan: {json.dumps(plan)}
Here are the tests (if any):\n{tests}
Write the function so it passes these tests.
Do not explain.
Output ONLY code in a ```python fenced block."""
    return ollama_run("goekdenizguelmez/JOSIEFIED-Qwen3:8b", prompt)

def judge(task: str, code: str, score: float, logs: str) -> str:
    prompt = f"""You are the judge.
Task: {task}
Candidate code:
{code}

Test results: {score:.2f}/1.0
Pytest logs:
{logs}

Give STRICT one-line verdict if solution is correct or not.
If wrong, also output a corrected version inside a ```python fenced block.
Do not explain anything extra."""
    return ollama_run("goekdenizguelmez/JOSIEFIED-Qwen3:8b", prompt)


# === Modes ===
def evaluation_mode(file_path: str, task: str):
    print("\n[MODE] Evaluation of user-provided code from file")
    if not pathlib.Path(file_path).exists():
        print(f"[ERROR] File not found: {file_path}")
        return

    user_code = pathlib.Path(file_path).read_text(encoding="utf-8")

    plan = planner()
    print("\n[Planner Output]\n", plan)

    tests = ""
    for t in plan.get("tasks", []):
        if t.get("type") == "test":
            raw_tests = testcase_gen(task, t.get("instruction", ""))
            tests = extract_code(raw_tests)
            print("\n[Generated Tests]\n", tests)

    if tests.strip():
        score, logs = run_tests(user_code, tests)
    else:
        score, logs = 0.0, "No tests generated"
    print("\n[Test Score]", score)

    verdict = judge(task, user_code, score, logs)
    print("\n[Judge Verdict]\n", verdict)


def auto_mode():
    print("\n[MODE] Full Auto Orchestration")
    plan = planner()
    print("\n[Planner Output]\n", plan)

    tests = ""
    for t in plan.get("tasks", []):
        if t.get("type") == "test":
            raw_tests = testcase_gen(t["instruction"], t.get("instruction", ""))
            tests = extract_code(raw_tests)
            print("\n[Generated Tests]\n", tests)

    task_instruction = plan["tasks"][0]["instruction"]
    raw_solver = solver(task_instruction, plan, tests)
    code = extract_code(raw_solver)
    print("\n[Solver Code]\n", code)

    if tests.strip():
        score, logs = run_tests(code, tests)
    else:
        score, logs = 0.0, "No tests generated"
    print("\n[Test Score]", score)

    verdict = judge(task_instruction, code, score, logs)
    print("\n[Judge Verdict]\n", verdict)


# === Main ===
if __name__ == "__main__":
    print("Choose mode:")
    print("1. Evaluation Mode (read code from txt file)")
    print("2. Full Auto Mode (prompt from myfile.txt)")
    mode = input("Enter 1 or 2: ").strip()

    if mode == "1":
        file_path = "myfile.txt" 
        TASK = input("\nEnter task description (prompt for what code is supposed to do): ").strip()
        evaluation_mode(file_path, TASK)

    elif mode == "2":
        auto_mode()
    else:
        print("Invalid choice.")
