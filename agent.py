import os
import subprocess
import json
import re
import tempfile
import shutil
from openai import OpenAI

client = OpenAI(
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)

REPO_PATH = None  # Will be set after cloning


def clone_repo(repo):
    """Clone the GitHub repo into a temp directory and return its path."""
    clone_dir = tempfile.mkdtemp(prefix="agent-clone-")
    print(f"   Cloning into: {clone_dir}")
    result = subprocess.run(
        ["gh", "repo", "clone", repo, clone_dir, "--", "--depth=1"],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        print(f"   ERROR cloning repo: {result.stderr}")
        return None
    return clone_dir


def get_issue(repo, issue_number):
    """Fetch issue details using GitHub CLI"""
    result = subprocess.run(
        ["gh", "issue", "view", str(issue_number), "--repo", repo, "--json",
         "title,body,labels,comments"],
        capture_output=True, text=True
    )
    return json.loads(result.stdout)


def get_repo_structure():
    """Get the current repo file structure"""
    result = subprocess.run(
        ["find", ".", "-type", "f", "-not", "-path", "./.git/*",
         "-not", "-path", "./node_modules/*", "-not", "-path", "./venv/*"],
        capture_output=True, text=True, cwd=REPO_PATH
    )
    return result.stdout


def read_file(filepath):
    """Read a file's contents from within the cloned repo"""
    full_path = os.path.join(REPO_PATH, filepath.lstrip("./"))
    try:
        with open(full_path, "r") as f:
            return f.read()
    except FileNotFoundError:
        return f"File not found: {full_path}"


def write_file(filepath, content):
    """Write content to a file inside the cloned repo"""
    full_path = os.path.join(REPO_PATH, filepath.lstrip("./"))
    os.makedirs(os.path.dirname(full_path) if os.path.dirname(full_path) else REPO_PATH, exist_ok=True)
    with open(full_path, "w") as f:
        f.write(content)
    return f"Written to {full_path}"


def run_command(command):
    """Run a shell command inside the cloned repo directory"""
    result = subprocess.run(
        command, shell=True, capture_output=True, text=True, cwd=REPO_PATH
    )
    return f"stdout: {result.stdout}\nstderr: {result.stderr}\nreturncode: {result.returncode}"


def create_branch_and_pr(repo, issue_number, branch_name, title, body):
    """Create a branch, commit changes, push, and open a PR"""
    commands = [
        f"git checkout -b {branch_name}",
        "git add -A",
        f'git commit -m "fix: {title}"',
        f"git push origin {branch_name}",
    ]

    for cmd in commands:
        result = run_command(cmd)
        print(f"  {cmd}: {result}")

    pr_result = subprocess.run(
        ["gh", "pr", "create", "--repo", repo,
         "--title", title, "--body", body,
         "--head", branch_name],
        capture_output=True, text=True, cwd=REPO_PATH
    )
    if pr_result.returncode != 0:
        print(f"  PR error: {pr_result.stderr}")
    return pr_result.stdout


def solve_issue(repo, issue_number):
    """Main workflow: clone repo, read issue, understand code, fix it, open PR"""
    global REPO_PATH

    print(f"\n0. Cloning repo '{repo}'...")
    REPO_PATH = clone_repo(repo)
    if not REPO_PATH:
        print("Failed to clone repo. Aborting.")
        return

    print(f"\n1. Fetching issue #{issue_number}...")
    issue = get_issue(repo, issue_number)
    print(f"   Title: {issue['title']}")

    print("\n2. Reading repo structure...")
    structure = get_repo_structure()

    print("\n3. Analyzing the issue and planning the fix...")

    messages = [
        {
            "role": "user",
            "content": f"""You are an expert software engineer. Here's a GitHub issue to fix.

ISSUE:
Title: {issue['title']}
Body: {issue['body']}

REPO STRUCTURE:
{structure}

Your job:
1. Identify which files need to change
2. Explain your approach in 2-3 sentences
3. List the exact files to read before making changes (use paths exactly as shown in REPO STRUCTURE)

Respond with JSON only, no extra text:
{{
    "approach": "your approach in 2-3 sentences",
    "files_to_read": ["./path/to/file1.py"]
}}"""
        }
    ]

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages
    )

    plan_text = response.choices[0].message.content
    json_match = re.search(r'\{.*\}', plan_text, re.DOTALL)
    if json_match:
        plan = json.loads(json_match.group())
    else:
        print("Could not parse plan. Raw response:")
        print(plan_text)
        return

    print(f"   Approach: {plan['approach']}")
    print(f"   Files to read: {plan['files_to_read']}")

    print("\n4. Reading relevant files...")
    file_contents = {}
    for filepath in plan['files_to_read']:
        content = read_file(filepath)
        file_contents[filepath] = content
        print(f"   Read: {filepath}")

    print("\n5. Generating the fix...")
    files_context = "\n\n".join(
        [f"--- {path} ---\n{content}" for path, content in file_contents.items()]
    )

    fix_messages = [
        {
            "role": "user",
            "content": f"""You are fixing this GitHub issue:

Title: {issue['title']}
Body: {issue['body']}

Your approach: {plan['approach']}

Here are the current file contents:

{files_context}

Write the complete fixed version of each file that needs to change.
Respond with JSON only, no extra text:
{{
    "changes": [
        {{"path": "./path/to/file.py", "content": "full file content here"}}
    ],
    "pr_description": "description of what was fixed and why"
}}"""
        }
    ]

    fix_response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=fix_messages
    )

    fix_text = fix_response.choices[0].message.content
    json_match = re.search(r'\{.*\}', fix_text, re.DOTALL)
    if json_match:
        fix = json.loads(json_match.group())
    else:
        print("Could not parse fix. Raw response:")
        print(fix_text)
        return

    print("\n6. Applying changes...")
    for change in fix['changes']:
        write_file(change['path'], change['content'])
        print(f"   Updated: {change['path']}")

    branch_name = f"fix/issue-{issue_number}"
    print(f"\n7. Creating branch '{branch_name}' and opening PR...")

    pr_url = create_branch_and_pr(
        repo, issue_number, branch_name,
        f"Fix #{issue_number}: {issue['title']}",
        fix['pr_description']
    )
    print(f"\n   PR created: {pr_url}")

    # Cleanup cloned repo
    shutil.rmtree(REPO_PATH, ignore_errors=True)
    print("Done.")


if __name__ == "__main__":
    repo = input("GitHub repo (e.g. username/repo-name): ")
    issue_number = input("Issue number to fix: ")
    solve_issue(repo, int(issue_number))
