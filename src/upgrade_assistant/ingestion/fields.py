import re

_LEADING_TAGS_RE = re.compile(r"^- ((?:\|\w+\|\s*)+)")
_TAG_RE = re.compile(r"\|(\w+)\|")


def extract_labels(first_line: str) -> list[str]:
    """All leading |Tag| markers right after the dash, as written in the source."""
    m = _LEADING_TAGS_RE.match(first_line)
    if not m:
        return []
    return _TAG_RE.findall(m.group(1))

_SYMBOL_RE = re.compile(r":(?:class|func|meth|data):`~?([^`\n]+)`")


def extract_symbols(text: str) -> list[str]:
    """Code names from :class:/:func:/:meth:/:data: roles, in order, without duplicates."""
    names = [m.strip() for m in _SYMBOL_RE.findall(text)]
    return list(dict.fromkeys(names))

SKLEARN_MODULES = frozenset({
    "metrics", "linear_model", "preprocessing", "ensemble", "utils", "cluster",
    "decomposition", "feature_selection", "model_selection", "datasets", "neighbors",
    "feature_extraction", "tree", "multioutput", "inspection", "covariance", "manifold",
    "base", "svm", "impute", "cross_decomposition", "multiclass", "calibration",
    "neural_network", "semi_supervised", "pipeline", "exceptions", "mixture", "compose",
    "kernel_approximation", "dummy", "random_projection", "discriminant_analysis",
    "gaussian_process", "kernel_ridge", "naive_bayes", "isotonic",
})


def normalize_symbol(name: str) -> str:
    if name.startswith("sklearn."):
        return name
    head, dot, _ = name.partition(".")
    if dot and head in SKLEARN_MODULES:
        return f"sklearn.{name}"
    return name


def normalize_symbols(names: list[str]) -> list[str]:
    return list(dict.fromkeys(normalize_symbol(n) for n in names))

_PR_RE = re.compile(r":pr:`(\d+)`")


def extract_pr_numbers(text: str) -> list[int]:
    """PR numbers cited in an entry, in order, without repeats."""
    return list(dict.fromkeys(int(n) for n in _PR_RE.findall(text)))


def pr_url(number: int) -> str:
    return f"https://github.com/scikit-learn/scikit-learn/pull/{number}"