"""Archive a committed course submission and validate the resulting ZIP."""

import argparse
import re
import stat
import subprocess
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {
    "README.md", "LICENSE", "requirements.txt", "report.pdf", "slides.pdf",
    "randsvd/rsvd.py", "randsvd/block_krylov.py", "tests/test_correctness.py",
    "experiments/run_all.py", "experiments/run_extra.py",
    "report/make_report.py", "report/make_slides.py",
    "results/raw/environment.json", "results/raw/E12_accuracy_timing_samples.csv",
    "results/raw/E13_sparse_timing_samples.csv", "results/raw/E13_sparse_matched_accuracy.csv",
    "results/figures/E12_matched_accuracy.png", "results/figures/E13_sparse_matched_accuracy.png",
}
EXCLUDED_DIRS = {".git", ".agents", ".codex", ".aws", ".venv", ".pytest_cache", "__pycache__"}
EXCLUDED_NAMES = {".ds_store", "id_rsa", "id_ed25519"}


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, check=True, stdout=subprocess.PIPE).stdout


def validate_archive(filename, root, commit):
    with ZipFile(filename) as archive:
        corrupt = archive.testzip()
        if corrupt is not None:
            raise ValueError(f"ZIP 中的文件无法读取：{corrupt}")

        files = set()
        for entry in archive.infolist():
            parts = PurePosixPath(entry.filename).parts
            if not parts or parts[0] != root or ".." in parts or "\\" in entry.filename:
                raise ValueError(f"归档路径不在 {root}/ 内：{entry.filename}")
            path = PurePosixPath(*parts[1:])
            lower_parts = set(part.lower() for part in parts[1:])
            if (lower_parts & EXCLUDED_DIRS or path.name.lower() in EXCLUDED_NAMES
                    or path.name.lower().startswith(".env")
                    or path.suffix.lower() in {".pyc", ".pyo", ".pem", ".key", ".p12"}
                    or stat.S_ISLNK(entry.external_attr >> 16)):
                raise ValueError(f"请从提交中移除：{entry.filename}")
            if not entry.is_dir():
                files.add(path.as_posix())

        missing = REQUIRED - files
        if missing:
            raise ValueError(f"缺少课程材料：{', '.join(sorted(missing))}")
        readme = archive.read(f"{root}/README.md").decode("utf-8")
        if f"> 最终提交：`{commit}`" not in readme.splitlines():
            raise ValueError("README 的提交号未展开，请检查归档提交中的 .gitattributes。")
        for pdf in ("report.pdf", "slides.pdf"):
            with archive.open(f"{root}/{pdf}") as file:
                if file.read(5) != b"%PDF-":
                    raise ValueError(f"{pdf} 不是有效的 PDF 文件")
        return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("student_id1", help="首位组员学号")
    parser.add_argument("student_id2", help="第二位组员学号")
    parser.add_argument("--ref", default="HEAD", help="要打包的 Git 提交或标签，默认为 HEAD")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist", help="ZIP 输出目录")
    args = parser.parse_args()
    ids = (args.student_id1, args.student_id2)
    if len(set(ids)) != 2 or not all(re.fullmatch(r"[0-9]+", value) for value in ids):
        parser.error("需要两个不同的纯数字学号。")

    name = f"final-{ids[0]}-{ids[1]}"
    destination = args.output_dir.resolve() / f"{name}.zip"
    try:
        commit = git("rev-parse", "--verify", "--end-of-options", f"{args.ref}^{{commit}}").decode().strip()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="archive-", dir=destination.parent) as directory:
            temporary = Path(directory) / destination.name
            git("archive", "--format=zip", f"--prefix={name}/", f"--output={temporary}", commit)
            count = validate_archive(temporary, name, commit)
            temporary.replace(destination)
    except (OSError, ValueError, BadZipFile, subprocess.CalledProcessError) as error:
        parser.exit(1, f"打包失败：{error}\n")
    print(f"{destination}\nGit commit {commit}\n{count} files")


if __name__ == "__main__":
    main()
