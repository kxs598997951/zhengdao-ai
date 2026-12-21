"""Inspect the actual installed project dependency graph, without network calls.

Use packaging if present, otherwise pip's bundled parser (pip must be available).
Only requirements reachable from this project are checked; unrelated packages in
a system-site-packages environment do not force needless upgrades.
"""
from importlib import metadata
from pathlib import Path

try:
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
except ModuleNotFoundError:
    from pip._vendor.packaging.requirements import Requirement
    from pip._vendor.packaging.utils import canonicalize_name


def read_requirements(path, seen=None):
    path=Path(path).resolve()
    seen=set() if seen is None else seen
    if path in seen:
        return []
    seen.add(path)
    result=[]
    for raw in path.read_text(encoding="utf-8").splitlines():
        line=raw.split("#",1)[0].strip()
        if not line:
            continue
        if line.startswith("-r "):
            result.extend(read_requirements(path.parent/line[3:].strip(),seen))
        else:
            result.append(Requirement(line))
    return result


def problems(requirements, lookup=metadata.distribution):
    """Return missing/incompatible requirements, including active transitive deps."""
    issues=[]
    visited=set()
    pending=[(r,"") for r in requirements]
    while pending:
        req,extra=pending.pop(0)
        if req.marker and not req.marker.evaluate({"extra":extra}):
            continue
        key=(canonicalize_name(req.name),str(req.specifier),tuple(sorted(req.extras)))
        if key in visited:
            continue
        visited.add(key)
        try:
            dist=lookup(req.name)
        except metadata.PackageNotFoundError:
            issues.append(f"{req}: missing")
            continue
        if req.specifier and not req.specifier.contains(dist.version,prereleases=True):
            issues.append(f"{req}: installed {dist.version}")
            continue
        if req.url:
            # The repository currently has no direct URL requirements. Do not
            # silently claim an arbitrary installed distribution is equivalent.
            issues.append(f"{req}: direct URL identity not verified")
            continue
        for requirement in dist.requires or ():
            child=Requirement(requirement)
            pending.extend((child,e) for e in ("",*sorted(req.extras)))
    return sorted(set(issues))
