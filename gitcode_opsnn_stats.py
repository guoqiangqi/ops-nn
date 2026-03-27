import argparse
import json
import os
import re
import sys
import time
import subprocess
from dataclasses import dataclass
from datetime import datetime, date, time as dtime
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import requests


GITCODE_API_BASE = "https://api.gitcode.com/api/v5"


def parse_iso_datetime(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    if isinstance(s, (int, float)):
        # Fallback: treat as unix timestamp (seconds)
        try:
            return datetime.fromtimestamp(s, tz=datetime.now().astimezone().tzinfo)
        except Exception:
            return None

    s = str(s).strip()
    if not s:
        return None

    # Common patterns: 2024-01-01T12:34:56Z / 2024-01-01T12:34:56+08:00 / 2024-01-01 12:34:56
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"

    try:
        dt = datetime.fromisoformat(s)
        return dt
    except ValueError:
        pass

    # Try space-separated without timezone
    try:
        dt = datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
        # Assume local timezone
        return dt.replace(tzinfo=datetime.now().astimezone().tzinfo)
    except Exception:
        return None


def parse_date_cutoff(d: str, end_of_day: bool = True) -> datetime:
    """
    把 YYYY-MM-DD 转成本地时区的截止 datetime。
    """
    y, m, day = [int(x) for x in d.split("-")]
    if end_of_day:
        t = dtime(23, 59, 59)
    else:
        t = dtime(0, 0, 0)
    local_tz = datetime.now().astimezone().tzinfo
    return datetime(y, m, day, t.hour, t.minute, t.second, tzinfo=local_tz)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_json(path: str) -> Any:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, obj: Any) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def get_login(user_obj: Any) -> Optional[str]:
    if not user_obj or not isinstance(user_obj, dict):
        return None
    for k in ("login", "username", "name", "user_name", "user", "id"):
        if k in user_obj and user_obj[k]:
            v = str(user_obj[k]).strip()
            if v:
                return v
    return None


def get_user_email(user_obj: Any) -> Optional[str]:
    """
    从 GitCode 用户资料对象里提取 email 字段（可能为空/被隐藏）。
    """
    if not user_obj or not isinstance(user_obj, dict):
        return None
    for k in ("email", "mail", "user_email"):
        v = user_obj.get(k)
        if v:
            v = str(v).strip()
            if v:
                return v
    return None


def fetch_user_profile_email(
    *,
    session: requests.Session,
    headers: Dict[str, str],
    api_base: str,
    login: str,
    cache_dir: str,
    use_cache: bool,
) -> Optional[str]:
    """
    调用 GitCode：GET /api/v5/users/{username}，并提取返回 JSON 里的 email 字段。
    注意：email 可能受隐私/权限影响而为空。
    """
    ensure_dir(cache_dir)
    cache_path = os.path.join(cache_dir, f"user_{login}.json")
    profile = request_json(
        session=session,
        url=f"{api_base}/users/{login}",
        params={},
        headers=headers,
        cache_path=cache_path,
        use_cache=use_cache,
        allow_404=True,
        not_found_value={},
    )
    if not isinstance(profile, dict):
        return None
    return get_user_email(profile)


def extract_commit_author_email(commit_obj: Any) -> Optional[str]:
    """
    从 commit 对象里提取 author email（字段名在不同接口返回里可能略有差异）。
    """
    if not commit_obj:
        return None
    if isinstance(commit_obj, dict):
        # 常见结构：{ "commit": { "author": { "name":..., "email":... } } }
        author = commit_obj.get("commit", {}).get("author", {}) if isinstance(commit_obj.get("commit"), dict) else {}
        if isinstance(author, dict) and author.get("email"):
            return str(author["email"]).strip()

        # 其它可能结构：author/email 直接在顶层
        author2 = commit_obj.get("author", {}) if isinstance(commit_obj.get("author"), dict) else {}
        if isinstance(author2, dict) and author2.get("email"):
            return str(author2["email"]).strip()

        # 一些平台可能直接给出 author_email
        for k in ("author_email", "email"):
            v = commit_obj.get(k)
            if v:
                return str(v).strip()
    return None


def fetch_compare_commits_author_emails(
    *,
    session: requests.Session,
    headers: Dict[str, str],
    api_base: str,
    owner: str,
    repo: str,
    base_sha: str,
    head_sha: str,
    cache_dir: str,
    use_cache: bool,
    allow_404: bool = True,
) -> Set[str]:
    """
    通过 compare base...head 获取 commits，并返回这些 commits 的 author email 集合。
    """
    ensure_dir(cache_dir)
    cache_path = os.path.join(cache_dir, f"compare_{base_sha[:10]}_{head_sha[:10]}.json")
    compare_url = f"{api_base}/repos/{owner}/{repo}/compare/{base_sha}...{head_sha}"
    resp = request_json(
        session=session,
        url=compare_url,
        params={},
        headers=headers,
        cache_path=cache_path,
        use_cache=use_cache,
        allow_404=allow_404,
        not_found_value={},
    )
    if not isinstance(resp, dict):
        return set()

    # commits 可能在不同字段名下
    commits = None
    for k in ("commits", "data", "results", "items"):
        v = resp.get(k)
        if isinstance(v, list):
            commits = v
            break
    if commits is None:
        commits = extract_list(resp)

    emails: Set[str] = set()
    for c in commits:
        email = extract_commit_author_email(c)
        if email:
            emails.add(email)
    return emails


def run_git(
    repo_path: str,
    args: List[str],
    timeout_sec: int = 1200,
) -> str:
    """
    在本地 git 仓库执行命令，返回 stdout 文本。
    """
    cp = subprocess.run(
        ["git"] + args,
        cwd=repo_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
    )
    if cp.returncode != 0:
        raise RuntimeError(f"git 命令失败: git {' '.join(args)}; stderr={cp.stderr[:300]}")
    return cp.stdout


def build_git_author_email_map(
    *,
    repo_path: str,
    cache_path: str,
    use_cache: bool,
    max_commits: int = 0,
) -> Dict[str, Set[str]]:
    """
    扫描 git log，构建 author.name -> author.email 的映射（name/email 可能为空，跳过空项）。
    输出 key 做了 lowercase 归一化：author_name_lower -> {emails}.
    """
    if use_cache and os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        out: Dict[str, Set[str]] = {}
        for k, v in raw.items():
            if isinstance(v, list):
                out[str(k).lower()] = set([str(x).strip() for x in v if x])
        return out

    # 使用 NUL 分隔避免换行问题；但 git log 不太容易输出 NUL，需要用行解析。
    # format: %aN|%aE
    git_args = ["log", "--all", "--format=%aN|%aE"]
    if max_commits and max_commits > 0:
        git_args.insert(2, f"--max-count={int(max_commits)}")

    stdout = run_git(repo_path=repo_path, args=git_args)
    mapping: Dict[str, Set[str]] = {}
    for line in stdout.splitlines():
        if "|" not in line:
            continue
        name, email = line.split("|", 1)
        name = (name or "").strip()
        email = (email or "").strip()
        if not name or not email:
            continue
        key = name.lower()
        mapping.setdefault(key, set()).add(email)

    ensure_dir(os.path.dirname(cache_path) or ".")
    if use_cache:
        serializable = {k: sorted(list(v)) for k, v in mapping.items()}
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(serializable, f, ensure_ascii=False, indent=2)
    return mapping


def extract_list(resp_json: Any) -> List[Any]:
    """
    兼容不同接口返回结构（数组可能在不同字段里）。
    """
    if resp_json is None:
        return []
    if isinstance(resp_json, list):
        return resp_json
    if not isinstance(resp_json, dict):
        return []
    for key in ("items", "data", "results", "pulls", "issues", "comments"):
        v = resp_json.get(key)
        if isinstance(v, list):
            return v
    # 兜底：如果 dict 里只有一个 list，就直接返回它
    list_candidates = []
    for _, v in resp_json.items():
        if isinstance(v, list):
            list_candidates.append(v)
    if len(list_candidates) == 1:
        return list_candidates[0]
    return []


def request_json(
    session: requests.Session,
    url: str,
    params: Dict[str, Any],
    headers: Dict[str, str],
    cache_path: Optional[str],
    use_cache: bool,
    allow_404: bool = False,
    not_found_value: Any = None,
    max_retries: int = 8,
    sleep_seconds: float = 0.2,
) -> Any:
    if cache_path and use_cache:
        cached = load_json(cache_path)
        if cached is not None:
            return cached

    last_err = None
    for attempt in range(max_retries):
        try:
            r = session.get(url, params=params, headers=headers, timeout=60)
            # Some endpoints return 204 No Content (e.g. merge check for merged PRs)
            if r.status_code == 204:
                if cache_path:
                    save_json(cache_path, {})
                time.sleep(sleep_seconds)
                return {}
            if r.status_code == 200:
                data = r.json()
                if cache_path:
                    save_json(cache_path, data)
                time.sleep(sleep_seconds)
                return data
            if r.status_code in (401, 403):
                raise RuntimeError(f"鉴权失败，HTTP {r.status_code}: {r.text[:300]}")
            if r.status_code == 404:
                if allow_404:
                    if cache_path:
                        save_json(cache_path, not_found_value)
                    time.sleep(sleep_seconds)
                    return not_found_value
                raise RuntimeError(f"接口不存在或路由错误，HTTP 404: {url}")

            # rate limit
            if r.status_code == 429:
                retry_after = r.headers.get("Retry-After")
                wait_s = float(retry_after) if retry_after else (2 ** attempt)
                time.sleep(wait_s)
                continue

            last_err = RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            time.sleep(2 ** attempt)
        except Exception as e:
            last_err = e
            time.sleep(2 ** attempt)

    raise RuntimeError(f"请求失败: {last_err}")


def paginate_get_all(
    session: requests.Session,
    url: str,
    base_params: Dict[str, Any],
    headers: Dict[str, str],
    cache_dir: Optional[str],
    cache_prefix: str,
    use_cache: bool,
    max_pages: int,
) -> List[Any]:
    """
    通用分页抓取：尽量按 page/per_page 方式实现。
    如果接口不支持分页，会在第一轮拿到全部/或直接报错。
    """
    all_items: List[Any] = []
    page = 1

    while page <= max_pages:
        params = dict(base_params)
        params["page"] = page
        params["per_page"] = params.get("per_page", 100)
        cache_path = None
        if cache_dir:
            ensure_dir(cache_dir)
            cache_path = os.path.join(cache_dir, f"{cache_prefix}_p{page}.json")

        data = request_json(
            session=session,
            url=url,
            params=params,
            headers=headers,
            cache_path=cache_path,
            use_cache=use_cache,
        )
        items = extract_list(data)
        if not items:
            break
        all_items.extend(items)
        # 若某页返回数量 < per_page 也可能表示结束
        if len(items) < int(params["per_page"]):
            break
        page += 1

    return all_items


def normalize_path(p: str) -> str:
    p = (p or "").replace("\\", "/").strip()
    p = p.lstrip("/")
    return p


def operator_id_from_path(path: str, mode: str) -> Optional[str]:
    """
    从 experimental/ 下的文件路径推导“算子ID”
    """
    if not path:
        return None
    p = normalize_path(path)
    if p.startswith("experimental/"):
        rel = p[len("experimental/") :]
    elif p == "experimental":
        return None
    else:
        return None

    if not rel:
        return None

    if mode == "top_dir":
        return rel.split("/", 1)[0]
    if mode == "file_stem":
        leaf = rel.split("/", -1)[-1]
        # remove extension
        return re.sub(r"\.[^.]+$", "", leaf)
    raise ValueError(f"未知 OPERATOR_ID_MODE: {mode}")


@dataclass(frozen=True)
class Cutoffs:
    c1: datetime
    c2: datetime


def main() -> None:
    parser = argparse.ArgumentParser(description="统计 GitCode 仓库 ops-nn 的 D1/D2 与 experimental 回收算子数。")
    parser.add_argument("--owner", default="cann", help="仓库 owner")
    parser.add_argument("--repo", default="ops-nn", help="仓库名")
    parser.add_argument("--token", default=os.environ.get("GITCODE_TOKEN", ""), help="GitCode Personal Access Token（建议用环境变量 GITCODE_TOKEN）")
    parser.add_argument("--cutoff1", default="2025-12-30", help="D1/D2/回收算子统计截止日期1（YYYY-MM-DD，本地时区，默认一天结束）")
    parser.add_argument("--cutoff2", default="", help="截止日期2（YYYY-MM-DD）。默认=今天")
    parser.add_argument("--experimental-dir", default="experimental", help="目录名（默认 experimental）")
    parser.add_argument("--operator-mode", default="top_dir", choices=["top_dir", "file_stem"], help="算子数目统计方式")
    parser.add_argument("--max-pages", type=int, default=200, help="分页最大页数（防止无限循环）")
    parser.add_argument("--no-cache", action="store_true", help="禁用本地缓存（会更慢且更容易触发限流）")
    parser.add_argument("--cache-dir", default=".cache_gitcode_opsnn", help="缓存目录（相对脚本运行目录）")
    parser.add_argument("--max-prs-debug", type=int, default=0, help="仅调试：限制处理前 N 个 PR（0=不限制）")
    parser.add_argument("--email-filter", default="", help="可选：筛选用户资料 email 中包含该子串（如 huawei）。为空则不做邮箱统计。")
    parser.add_argument("--email-cache-subdir", default="users", help="用户资料缓存子目录名（相对 --cache-dir）")
    parser.add_argument("--email-max-users", type=int, default=0, help="可选：最多查询多少个用户（0=不限制），用于快速验证/限流")
    parser.add_argument(
        "--email-method",
        default="profile",
        choices=["profile", "commit", "local_git"],
        help="邮箱来源：profile=用户资料email；commit=提交author email（不依赖主页配置）；local_git=从本地git作者name/email映射",
    )
    parser.add_argument("--local-repo-path", default=os.path.join(os.getcwd(), "ops-nn"), help="local_git 模式下 ops-nn 本地仓库路径")
    parser.add_argument("--local-git-max-commits", type=int, default=0, help="local_git 扫描 git log 最多提交数（0=不限制；可能较慢）")
    args = parser.parse_args()

    if not args.token:
        print("缺少 token：请设置环境变量 GITCODE_TOKEN 或使用 --token。", file=sys.stderr)
        sys.exit(2)

    cutoff2_str = args.cutoff2 if args.cutoff2 else date.today().isoformat()
    cutoffs = Cutoffs(c1=parse_date_cutoff(args.cutoff1), c2=parse_date_cutoff(cutoff2_str))
    if cutoffs.c2 < cutoffs.c1:
        raise SystemExit("cutoff2 早于 cutoff1，请检查参数。")

    cache_dir = args.cache_dir
    use_cache = not args.no_cache

    ensure_dir(cache_dir)
    headers = {"Authorization": f"Bearer {args.token}"}

    session = requests.Session()
    session.headers.update({"Accept": "application/json"})

    owner = args.owner
    repo = args.repo

    # 1) 拉 PR 列表 + 提取 PR 创建者（用于 D1）
    pulls_url = f"{GITCODE_API_BASE}/repos/{owner}/{repo}/pulls"
    # 这里 state=all 尽量覆盖 closed/merged
    pulls_items = paginate_get_all(
        session=session,
        url=pulls_url,
        base_params={"state": "all", "sort": "created_at", "order": "asc"},
        headers=headers,
        cache_dir=os.path.join(cache_dir, "pulls"),
        cache_prefix="pulls",
        use_cache=use_cache,
        max_pages=args.max_pages,
    )

    pulls = []
    for p in pulls_items:
        pid = p.get("number") or p.get("id")
        if pid is None:
            continue
        pulls.append(p)

    if args.max_prs_debug and len(pulls) > args.max_prs_debug:
        pulls = pulls[: args.max_prs_debug]

    # 2) 拉 Issue 列表 + 提取 Issue 创建者（用于 D1）
    issues_url = f"{GITCODE_API_BASE}/repos/{owner}/{repo}/issues"
    issues_items = paginate_get_all(
        session=session,
        url=issues_url,
        base_params={"state": "all", "sort": "created_at", "order": "asc"},
        headers=headers,
        cache_dir=os.path.join(cache_dir, "issues"),
        cache_prefix="issues",
        use_cache=use_cache,
        max_pages=args.max_pages,
    )
    issues = []
    for it in issues_items:
        num = it.get("number") or it.get("id")
        if num is None:
            continue
        issues.append(it)

    # 3) 拉所有 Issue 评论（用于 D1）
    issue_comments_url = f"{GITCODE_API_BASE}/repos/{owner}/{repo}/issues/comments"
    issue_comments_items = paginate_get_all(
        session=session,
        url=issue_comments_url,
        base_params={},
        headers=headers,
        cache_dir=os.path.join(cache_dir, "issue_comments"),
        cache_prefix="issue_comments",
        use_cache=use_cache,
        max_pages=args.max_pages,
    )

    # 4) 拉所有 PR 评论（用于 D1）：逐 PR 拉 comments
    #    由于 PR comments 接口是否支持分页/是否可一次性拉全仓未知，所以这里做逐 PR 抓取。
    d1_users_c1: Set[str] = set()
    d1_users_c2: Set[str] = set()
    d2_users_c1: Set[str] = set()
    d2_users_c2: Set[str] = set()

    # 添加 Issue 创建者（D1）
    for it in issues:
        created_at = parse_iso_datetime(it.get("created_at"))
        if not created_at:
            continue
        login = get_login(it.get("user"))
        if not login:
            continue
        if created_at <= cutoffs.c1:
            d1_users_c1.add(login)
            d1_users_c2.add(login)
        elif created_at <= cutoffs.c2:
            d1_users_c2.add(login)

    # 添加 PR 创建者（D1）
    for p in pulls:
        created_at = parse_iso_datetime(p.get("created_at"))
        if not created_at:
            continue
        login = get_login(p.get("user"))
        if not login:
            continue
        if created_at <= cutoffs.c1:
            d1_users_c1.add(login)
            d1_users_c2.add(login)
        elif created_at <= cutoffs.c2:
            d1_users_c2.add(login)

    # 添加 Issue 评论作者（D1）
    for c in issue_comments_items:
        created_at = parse_iso_datetime(c.get("created_at") or c.get("comment_created_at"))
        if not created_at or not isinstance(created_at, datetime):
            continue
        login = get_login(c.get("user"))
        if not login:
            continue
        if created_at <= cutoffs.c1:
            d1_users_c1.add(login)
            d1_users_c2.add(login)
        elif created_at <= cutoffs.c2:
            d1_users_c2.add(login)

    # 5) 计算 merged PR -> D2 + 以及 experimental 目录相关的“回收算子数”
    experimental_dir = args.experimental_dir.strip("/").strip()
    if experimental_dir != "experimental":
        # 目前 operator_id_from_path 写死了 experimental/ 前缀；如果你需要自定义，可自行扩展 operator_id_from_path。
        raise SystemExit("脚本当前仅支持 experimental 作为目录名（operator_id_from_path 默认前缀 experimental/）。")
    mode = args.operator_mode

    merged_operator_ids_c1: Set[str] = set()
    merged_operator_ids_c2: Set[str] = set()
    merged_prs_seen = 0

    for idx, pr in enumerate(pulls):
        pr_number = pr.get("number")
        pr_author = get_login(pr.get("user"))
        if pr_number is None or not pr_author:
            continue

        # 5.1 PR merge 状态/合并时间
        # 优先使用 PR 列表/详情中的 merged_at（更稳定、也更容易拿到合入时间）
        merged_at = parse_iso_datetime(pr.get("merged_at") or pr.get("merge_at") or pr.get("mergedAt") or pr.get("mergedDate"))
        if not merged_at:
            # 兜底：拉 PR 详情再取 merged_at
            pr_detail_url = pr.get("url") or f"{GITCODE_API_BASE}/repos/{owner}/{repo}/pulls/{pr_number}"
            pr_detail_cache = os.path.join(cache_dir, "pulls_detail", f"pr_{pr_number}.json")
            pr_detail = request_json(
                session=session,
                url=pr_detail_url,
                params={},
                headers=headers,
                cache_path=pr_detail_cache,
                use_cache=use_cache,
            )
            if isinstance(pr_detail, dict):
                merged_at = parse_iso_datetime(
                    pr_detail.get("merged_at")
                    or pr_detail.get("merge_at")
                    or pr_detail.get("mergedAt")
                    or pr_detail.get("mergedDate")
                )

        merged = bool(merged_at)
        if merged:
            merged_prs_seen += 1

        if merged and merged_at:
            if merged_at <= cutoffs.c1:
                d2_users_c1.add(pr_author)
                d2_users_c2.add(pr_author)
            elif merged_at <= cutoffs.c2:
                d2_users_c2.add(pr_author)

        # 5.2 PR comments（D1）：逐 PR 获取
        pr_comments_url = f"{GITCODE_API_BASE}/repos/{owner}/{repo}/pulls/{pr_number}/comments"
        pr_comments_items = paginate_get_all(
            session=session,
            url=pr_comments_url,
            base_params={},
            headers=headers,
            cache_dir=os.path.join(cache_dir, "pr_comments"),
            cache_prefix=f"pr_{pr_number}_comments",
            use_cache=use_cache,
            max_pages=max(1, args.max_pages // 5),
        )
        for c in pr_comments_items:
            created_at = parse_iso_datetime(c.get("created_at") or c.get("comment_created_at"))
            if not created_at:
                continue
            login = get_login(c.get("user"))
            if not login:
                continue
            if created_at <= cutoffs.c1:
                d1_users_c1.add(login)
                d1_users_c2.add(login)
            elif created_at <= cutoffs.c2:
                d1_users_c2.add(login)

        # 5.3 回收算子数：只统计已 merge PR
        if merged and merged_at:
            # 为减少文件接口调用：如果 merged_at 已经晚于 cutoff2，则不需要。
            if merged_at > cutoffs.c2:
                continue

            pr_files_url = f"{GITCODE_API_BASE}/repos/{owner}/{repo}/pulls/{pr_number}/files"
            pr_files_cache_path = os.path.join(cache_dir, "pr_files", f"files_{pr_number}.json")
            files_data = request_json(
                session=session,
                url=pr_files_url,
                params={},
                headers=headers,
                cache_path=pr_files_cache_path,
                use_cache=use_cache,
            )
            files_items = extract_list(files_data)

            for f in files_items:
                # 常见字段名：filename/path/file_path
                file_path = f.get("filename") or f.get("path") or f.get("file_path") or f.get("name")
                if not file_path:
                    continue
                op_id = operator_id_from_path(str(file_path), mode=mode)
                if not op_id:
                    continue
                if merged_at <= cutoffs.c1:
                    merged_operator_ids_c1.add(op_id)
                    merged_operator_ids_c2.add(op_id)
                else:
                    merged_operator_ids_c2.add(op_id)

        if (idx + 1) % 10 == 0:
            print(f"[进度] 已处理 PR: {idx+1}/{len(pulls)}", file=sys.stderr)

    print("=== 统计结果 ===")
    print(f"截止1: {args.cutoff1}  D1={len(d1_users_c1)}  D2={len(d2_users_c1)}  回收算子数={len(merged_operator_ids_c1)}")
    print(
        f"截止2: {cutoff2_str}  D1={len(d1_users_c2)}  D2={len(d2_users_c2)}  回收算子数={len(merged_operator_ids_c2)}"
    )
    print(f"(debug) 检测到 merged PR 数量={merged_prs_seen}，merged PR 作者去重={len(d2_users_c2)}", file=sys.stderr)

    # 6) 可选：按 email 子串筛选
    if args.email_filter:
        needles = [x.strip().lower() for x in str(args.email_filter).split(",") if x.strip()]
        if not needles:
            needles = [str(args.email_filter).strip().lower()]

        def email_matches(email: Optional[str]) -> bool:
            if not email:
                return False
            e = str(email).lower()
            return any(k in e for k in needles)
        if args.email_method == "profile":
            users_cache_dir = os.path.join(cache_dir, args.email_cache_subdir)

            def count_by_email(user_set: Set[str]) -> int:
                matches = 0
                queried = 0
                for login in sorted(user_set):
                    if args.email_max_users and queried >= args.email_max_users:
                        break
                    queried += 1
                    email = fetch_user_profile_email(
                        session=session,
                        headers=headers,
                        api_base=GITCODE_API_BASE,
                        login=login,
                        cache_dir=users_cache_dir,
                        use_cache=use_cache,
                    )
                    if email_matches(email):
                        matches += 1
                return matches

            d1c1_em = count_by_email(d1_users_c1)
            d2c1_em = count_by_email(d2_users_c1)
            union_c1_em = count_by_email(d1_users_c1 | d2_users_c1)
            d1c2_em = count_by_email(d1_users_c2)
            d2c2_em = count_by_email(d2_users_c2)
            union_c2_em = count_by_email(d1_users_c2 | d2_users_c2)

        elif args.email_method == "commit":
            # commit method：从 PR commits 的 author email 中做匹配
            # 由于 issue 评论者未必有代码提交，这里仅为 D2 PR 作者做 email 映射。
            compare_cache_dir = os.path.join(cache_dir, "compare_commits")
            target_logins = set(d2_users_c1) | set(d2_users_c2)

            # 为每个 login 只取一个（第一个）merged PR 来拉 commits，提高速度
            login_to_emails: Dict[str, Set[str]] = {}
            processed = 0
            pr_iter_order = sorted(
                pulls,
                key=lambda x: (
                    parse_iso_datetime(
                        x.get("merged_at") or x.get("merge_at") or x.get("mergedAt") or x.get("mergedDate")
                    )
                    .timestamp()
                    if parse_iso_datetime(x.get("merged_at") or x.get("merge_at") or x.get("mergedAt") or x.get("mergedDate"))
                    else 0
                ),
            )
            for pr in pr_iter_order:
                pr_author = get_login(pr.get("user"))
                if not pr_author:
                    continue
                if pr_author not in target_logins:
                    continue
                if pr_author in login_to_emails:
                    continue

                merged_at = parse_iso_datetime(
                    pr.get("merged_at") or pr.get("merge_at") or pr.get("mergedAt") or pr.get("mergedDate")
                )
                if not merged_at:
                    continue

                diff_refs = pr.get("diff_refs") if isinstance(pr.get("diff_refs"), dict) else {}
                base_sha = diff_refs.get("base_sha") if isinstance(diff_refs, dict) else None
                head_sha = diff_refs.get("head_sha") if isinstance(diff_refs, dict) else None
                if not base_sha or not head_sha:
                    continue

                emails = fetch_compare_commits_author_emails(
                    session=session,
                    headers=headers,
                    api_base=GITCODE_API_BASE,
                    owner=owner,
                    repo=repo,
                    base_sha=str(base_sha),
                    head_sha=str(head_sha),
                    cache_dir=compare_cache_dir,
                    use_cache=use_cache,
                )
                login_to_emails[pr_author] = emails
                processed += 1
                if args.email_max_users and processed >= args.email_max_users:
                    break

            def has_needle(emails: Set[str]) -> bool:
                for e in emails:
                    if email_matches(e):
                        return True
                return False

            # d1/d2/email 在 commit method 下只能保证覆盖 D2 PR 作者
            def count_from_d2(user_set: Set[str]) -> int:
                cnt = 0
                for login in user_set:
                    emails = login_to_emails.get(login, set())
                    if emails and has_needle(emails):
                        cnt += 1
                return cnt

            d2c1_em = count_from_d2(d2_users_c1)
            d2c2_em = count_from_d2(d2_users_c2)
            d1c1_em = count_from_d2(d1_users_c1)
            d1c2_em = count_from_d2(d1_users_c2)
            union_c1_em = count_from_d2(d1_users_c1 | d2_users_c1)
            union_c2_em = count_from_d2(d1_users_c2 | d2_users_c2)

        else:
            # local_git method：从本地 git log 的 author.name/email 映射做匹配
            repo_path = args.local_repo_path
            if not os.path.exists(repo_path):
                raise SystemExit(f"--local-repo-path 不存在：{repo_path}")
            git_dir = os.path.join(repo_path, ".git")
            if not os.path.exists(git_dir):
                raise SystemExit(f"未找到 git 仓库：缺少 .git 目录/文件（{git_dir} 不存在）")

            # 用 HEAD sha 做缓存键
            head_sha = run_git(repo_path=repo_path, args=["rev-parse", "HEAD"], timeout_sec=120).strip()
            map_cache_path = os.path.join(cache_dir, "git_author_email_map", f"map_{head_sha[:12]}.json")
            author_map = build_git_author_email_map(
                repo_path=repo_path,
                cache_path=map_cache_path,
                use_cache=use_cache,
                max_commits=args.local_git_max_commits,
            )

            def count_from_local(user_set: Set[str]) -> int:
                cnt = 0
                for login in user_set:
                    login_key = (login or "").strip().lower()
                    emails = author_map.get(login_key, set())
                    if not emails:
                        continue
                    for e in emails:
                        if email_matches(e):
                            cnt += 1
                            break
                return cnt

            d1c1_em = count_from_local(d1_users_c1)
            d2c1_em = count_from_local(d2_users_c1)
            union_c1_em = count_from_local(d1_users_c1 | d2_users_c1)
            d1c2_em = count_from_local(d1_users_c2)
            d2c2_em = count_from_local(d2_users_c2)
            union_c2_em = count_from_local(d1_users_c2 | d2_users_c2)

        print("\n=== Email 筛选结果 ===")
        print(f"email 关键词（任意命中）：{', '.join(needles)}  email-method={args.email_method}")
        print(f"截止1：D1={d1c1_em}  D2={d2c1_em}  (D1∪D2)={union_c1_em}")
        print(f"截止2：D1={d1c2_em}  D2={d2c2_em}  (D1∪D2)={union_c2_em}")
        if args.email_method == "commit":
            print("说明：commit method 只为 D2 PR 作者做 email 映射；D1 中非 PR 作者/仅评论者可能无法统计到。")
        if args.email_method == "local_git":
            print("说明：local_git method 使用 git author.name 精确匹配 GitCode login（不区分大小写），再检查 author.email 是否包含筛选子串。")

    print("\n注释：")
    print("- D1 口径：issue/PR 创建者 + issue/PR 评论作者（created_at <= 截止日）去重。")
    print("- D2 口径：merge 接口返回 merged=true 且 merged_at <= 截止日 的 PR 作者去重。")
    print(f"- 回收算子数口径：统计 merged PR 中涉及 `experimental/` 的文件，按 operator-mode=`{mode}` 归并去重。")


if __name__ == "__main__":
    main()

