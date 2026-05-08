import subprocess


def run_cmd(cmd: list[str], title: str | None = None) -> None:
    if title:
        print(f"\n=== {title} ===")
    
    print("Running:", subprocess.list2cmdline(cmd))
    
    subprocess.run(cmd, check=True)
