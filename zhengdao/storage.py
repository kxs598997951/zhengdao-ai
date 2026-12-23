"""One project-local storage policy; never move or merge existing user data."""
import os
import shutil
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent


def _populated(path):
    if not path.exists():
        return False
    if not path.is_dir():
        raise ValueError(f'数据位置不是目录：{path}')
    return any(path.iterdir())


def data_root(project=PROJECT, explicit=None, *, legacy=None, models=None, environ=None):
    """Prefer project-local data on fresh installs; reuse old data in place."""
    project = Path(project).resolve()
    env = os.environ if environ is None else environ
    local = (project/'local-data').resolve()
    legacy = Path(legacy if legacy is not None else Path.home()/'.zhengdao-ai').expanduser().resolve()
    choice = explicit if explicit is not None else env.get('ZHENGDAO_DATA_DIR')
    if choice:
        chosen = Path(choice).expanduser().resolve()
    else:
        project_legacy = (project/'.zhengdao-ai').resolve()
        existing = [p for p in dict.fromkeys((local, project_legacy, legacy)) if _populated(p)]
        if len(existing) > 1:
            raise ValueError('多个新旧数据目录同时存在；请通过 --personal-dir 或 ZHENGDAO_DATA_DIR 明确选择，禁止自动合并。')
        chosen = existing[0] if existing else local
    reserved = [project/name for name in ('.bootstrap', '.venv', 'models', 'logs', '.git', 'zhengdao', 'scripts', 'tests', 'docs')]
    if models is not None:
        reserved.append(Path(models))
    if chosen == project or chosen in project.parents or any(
            chosen == p.resolve() or p.resolve() in chosen.parents or chosen in p.resolve().parents for p in reserved):
        raise ValueError(f'学习数据目录不能与项目、模型、环境或缓存目录重叠：{chosen}')
    if chosen.exists() and not chosen.is_dir():
        raise ValueError(f'数据位置不是目录：{chosen}')
    return chosen


def resolve_layout(project=PROJECT, *, models=None, personal=None, legacy=None, environ=None):
    """Use one validated layout for the launcher and the desktop."""
    project = Path(project).resolve()
    model_dir = Path(models if models is not None else project/'models').expanduser().resolve()
    reserved = [project/name for name in ('.bootstrap', '.venv', '.git', 'logs', 'local-data', '.zhengdao-ai', 'zhengdao', 'scripts', 'tests', 'docs')]
    if model_dir == project or model_dir in project.parents or any(
            model_dir == p.resolve() or p.resolve() in model_dir.parents or model_dir in p.resolve().parents for p in reserved):
        raise ValueError(f'模型目录与程序、学习数据或缓存目录重叠：{model_dir}')
    if model_dir.exists() and not model_dir.is_dir():
        raise ValueError(f'模型位置不是目录：{model_dir}')
    data = data_root(project, personal, models=model_dir, legacy=legacy, environ=environ)
    return model_dir, data


def configure_cache(project=PROJECT, *, tools=None):
    """Keep existing bootstrap cache locations; only affect this process tree."""
    tools = Path(tools if tools is not None else Path(project)/'.bootstrap').resolve()
    cache = tools/'cache'
    temp = tools/'temp'
    hf = cache/'huggingface'
    paths = {
        'PIP_CACHE_DIR': cache/'pip', 'HF_HOME': hf, 'HF_HUB_CACHE': hf/'hub',
        'HF_ASSETS_CACHE': hf/'assets', 'HF_XET_CACHE': hf/'xet',
        'TORCH_HOME': cache/'torch', 'XDG_CACHE_HOME': cache,
        'TORCHINDUCTOR_CACHE_DIR': cache/'torchinductor', 'TRITON_CACHE_DIR': cache/'triton',
        'UV_CACHE_DIR': tools/'uv-cache', 'UV_PYTHON_INSTALL_DIR': tools/'python',
        'TEMP': temp, 'TMP': temp, 'TMPDIR': temp,
        'ZHENGDAO_STAGE_DIR': temp/'model-stages',
    }
    for path in set(paths.values()):
        path.mkdir(parents=True, exist_ok=True)
    os.environ.update({k: str(v) for k, v in paths.items()})
    tempfile.tempdir = None
    return paths


def stage_root(project=PROJECT):
    root = Path(os.environ.get('ZHENGDAO_STAGE_DIR') or Path(project)/'.bootstrap'/'temp'/'model-stages').expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def describe(data, models, project=PROJECT):
    """Report actual paths and free disk capacity without copying or deleting files."""
    data, models, project = (Path(p).resolve() for p in (data, models, project))
    def free(path):
        current = path
        while not current.exists():
            if current == current.parent:
                raise OSError(f'存储磁盘不可用：{path}')
            current = current.parent
        return round(shutil.disk_usage(current).free/1024**3, 2)
    return dict(data=str(data), database=str(data/'learning'/'photos.sqlite3'),
                accepted=str(data/'accepted'), jobs=str(data/'learning'/'jobs'),
                evaluations=str(data/'learning'/'evaluations'), models=str(models),
                registries=str(data), cache=str(project/'.bootstrap'/'cache'),
                temporary=str(Path(os.environ.get('ZHENGDAO_STAGE_DIR') or project/'.bootstrap'/'temp'/'model-stages').resolve()),
                logs=str(project/'logs'), data_free_gib=free(data),
                model_free_gib=free(models), project_free_gib=free(project),
                external_data=not data.is_relative_to(project))
