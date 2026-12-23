"""Apply a trusted ZhengdaoAI source ZIP without replacing runtime or user data.

Dry run by default. Close the desktop and all model workers before --apply.
"""
import argparse
import os
import re
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

ROOT_FILES = {
    '.gitignore', 'AGENTS.md', 'CHANGELOG.md', 'DEVELOPMENT_STATUS.md', 'README.md',
    'config.example.json', 'models.lock.json', 'quality.lock.json', 'vision-alternatives.lock.json',
    'vision-training.lock.json', 'requirements.txt', 'requirements-full.txt',
    'requirements-lama.txt', 'requirements-quality.txt', '启动正道的光AI.cmd', '启动正道的光AI.command',
}
CODE_DIRS = {'zhengdao': {'.py'}, 'scripts': {'.py', '.ps1', '.sh', '.json'},
             'tests': {'.py'}, 'docs': {'.md'}, 'workflows': {'.json'}}
MAX_BYTES = 64 * 1024 * 1024
VERSION = re.compile(r'__version__\s*=\s*[\'"](\d+)\.(\d+)\.(\d+)(?:-dev\.(\d+))?[\'"]')


def version(raw):
    m = VERSION.search(raw.decode('utf-8'))
    if not m:
        raise ValueError('无法识别项目版本')
    return tuple(map(int, m.groups()[:3])) + (int(m[4]) if m[4] else 10**9,)


def safe_name(raw):
    if '\\' in raw or ':' in raw or raw.startswith('/'):
        raise ValueError('压缩包路径不安全：' + raw)
    parts = raw.rstrip('/').split('/')
    if any(p in ('', '.', '..') or p.rstrip(' .') != p or any(ord(c) < 32 or c in '<>"|?*' for c in p)
           or re.fullmatch(r'(?i:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?', p) for p in parts):
        raise ValueError('压缩包路径不安全：' + raw)
    return parts


def allowed(parts):
    if tuple(parts) == ('tests', 'required-regression.json'):
        return True
    if len(parts) == 1:
        return parts[0] in ROOT_FILES
    if len(parts) == 2:
        return PurePosixPath(parts[-1]).suffix in CODE_DIRS.get(parts[0], ())
    return False


def checked_path(root, parts):
    p = root
    for name in parts:
        p = p/name
        if p.is_symlink() or getattr(p, 'is_junction', lambda: False)():
            raise ValueError('拒绝经过链接或目录联接：' + str(p))
        if p.exists() and p.resolve() != p:
            raise ValueError('路径重定向：' + str(p))
    return p


def inventory(archive):
    files, seen, tops = {}, set(), set()
    total = 0
    for info in archive.infolist():
        parts = safe_name(info.filename)
        tops.add(parts[0])
        mode = info.external_attr >> 16
        if stat.S_ISLNK(mode):
            raise ValueError('压缩包含链接：' + info.filename)
        if info.is_dir():
            continue
        if len(parts) < 2 or not allowed(parts[1:]):
            raise ValueError('压缩包含非代码文件：' + info.filename)
        key = '/'.join(parts[1:])
        if key.casefold() in seen:
            raise ValueError('压缩包存在重复或大小写冲突：' + key)
        seen.add(key.casefold())
        total += info.file_size
        if total > MAX_BYTES:
            raise ValueError('代码压缩包超出大小限制')
        files[key] = info
    if len(tops) != 1 or 'zhengdao/__init__.py' not in files or 'scripts/bootstrap.py' not in files:
        raise ValueError('需要完整的 GitHub 项目源码 ZIP')
    return files


def apply_update(source, destination, *, apply=False):
    root = Path(destination).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError('目标必须为现有项目目录')
    current = checked_path(root, ('zhengdao', '__init__.py'))
    if not current.is_file() or not checked_path(root, ('scripts', 'bootstrap.py')).is_file():
        raise ValueError('目标不是已有的正道的光 AI 项目目录')
    with zipfile.ZipFile(source) as archive:
        files = inventory(archive)
        if version(archive.read(files['zhengdao/__init__.py'])) < version(current.read_bytes()):
            raise ValueError('禁止降级覆盖现有版本')
        plan = []
        for name, info in sorted(files.items()):
            target = checked_path(root, name.split('/'))
            if target.exists() and not target.is_file():
                raise ValueError('目标文件与目录冲突：' + str(target))
            if target.parent.exists() and not target.parent.is_dir():
                raise ValueError('目标父目录无效：' + str(target.parent))
            data = archive.read(info)  # CRC verified before any update.
            if target.is_file() and target.read_bytes() == data:
                continue
            plan.append((name, data, target.exists()))
        result = {'target': str(root), 'files': [x[0] for x in plan], 'applied': False}
        if not apply or not plan:
            return result
        backups = checked_path(root, ('.bootstrap', 'update-backups'))
        backups.mkdir(parents=True, exist_ok=True)
        backup = Path(tempfile.mkdtemp(prefix='code-', dir=backups))
        result['backup'] = str(backup)
        for name, _, exists in plan:
            if exists:
                old = backup/name
                old.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root/name, old)
        done = []
        try:
            for name, data, exists in plan:
                target = checked_path(root, name.split('/'))
                target.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp = tempfile.mkstemp(prefix='.update-', dir=target.parent)
                try:
                    with os.fdopen(fd, 'wb') as stream:
                        stream.write(data)
                        stream.flush(); os.fsync(stream.fileno())
                    if exists:
                        shutil.copymode(target, tmp)
                    os.replace(tmp, target)
                    done.append((name, exists))
                finally:
                    Path(tmp).unlink(missing_ok=True)
        except BaseException:
            for name, existed in reversed(done):
                target = root/name
                if existed:
                    shutil.copy2(backup/name, target)
                else:
                    target.unlink(missing_ok=True)
            raise
        result['applied'] = True
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path, help='可信 GitHub 源码 ZIP')
    p.add_argument('destination', type=Path, help='现有项目目录')
    p.add_argument('--apply', action='store_true', help='关闭应用和训练后才执行覆盖；默认仅预览')
    a = p.parse_args()
    try:
        result = apply_update(a.source, a.destination, apply=a.apply)
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        p.exit(1, f'更新未完成：{exc}\n')
    import json
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
