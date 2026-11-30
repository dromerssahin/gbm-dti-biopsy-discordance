"""Environment, hardware and leakage_guard self-test."""
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REPORT = ROOT / "projects/p01_gbm_peritumoral/reports/audit_env_report.json"

PKGS = {  # pip name -> import name
    "numpy": "numpy", "pandas": "pandas", "pyarrow": "pyarrow", "scipy": "scipy",
    "statsmodels": "statsmodels", "openpyxl": "openpyxl", "pyyaml": "yaml", "tqdm": "tqdm",
    "scikit-learn": "sklearn", "xgboost": "xgboost", "lightgbm": "lightgbm",
    "catboost": "catboost", "shap": "shap", "lifelines": "lifelines",
    "imbalanced-learn": "imblearn", "SimpleITK": "SimpleITK", "nibabel": "nibabel",
    "matplotlib": "matplotlib", "seaborn": "seaborn", "pytest": "pytest",
    "pyradiomics": "radiomics",
}

res = {}

# 1 python
venv = ROOT / ".venv"
exe = Path(sys.prefix).resolve()
res["python"] = {
    "version": platform.python_version(), "executable": sys.executable,
    "prefix": sys.prefix,
    "is_3_11": sys.version_info[:2] == (3, 11),
    "in_venv": exe == venv.resolve() and not sys.executable.startswith("/usr/bin"),
}

# 2 packages
pk = {}
for name, mod in PKGS.items():
    try:
        m = importlib.import_module(mod)
        ver = getattr(m, "__version__", None)
        if ver is None:
            from importlib.metadata import version
            ver = version(name)
        pk[name] = {"status": "OK", "version": str(ver)}
    except Exception as e:
        pk[name] = {"status": "FAIL", "error": f"{type(e).__name__}: {e}"}
res["packages"] = pk

# 3 hardware
try:
    import psutil
    ram = psutil.virtual_memory().total / 1e9
except Exception:
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
gpu = {"nvidia_smi": False}
if shutil.which("nvidia-smi"):
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
        gpu = {"nvidia_smi": out.returncode == 0, "info": out.stdout.strip().splitlines()}
        o2 = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=20).stdout
        gpu["cuda_version"] = o2.split("CUDA Version:")[1].split()[0] if "CUDA Version:" in o2 else None
    except Exception as e:
        gpu["error"] = str(e)
res["hardware"] = {"cpu_cores": os.cpu_count(), "ram_gb": round(ram, 1), "gpu": gpu}

# 4 leakage guard
lg = {}
try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from core import leakage_guard as g

    try:
        g.assert_patient_disjoint(["a", "b"], ["b", "c"]); lg["overlap_raises"] = False
    except ValueError:
        lg["overlap_raises"] = True
    try:
        g.assert_patient_disjoint(["a"], ["c"]); lg["disjoint_passes"] = True
    except ValueError:
        lg["disjoint_passes"] = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lg["auc_0.97_flag"] = g.audit_auc_suspicion(0.97, "test")
        lg["auc_0.80_flag"] = g.audit_auc_suspicion(0.80, "test")
    lg["auc_alert_ok"] = lg["auc_0.97_flag"] == "CRITICAL_LEAKAGE_ALERT" and lg["auc_0.80_flag"] == "OK"
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression())])
    g.assert_pipeline_only(pipe)
    try:
        g.assert_pipeline_only(LogisticRegression()); lg["bare_estimator_rejected"] = False
    except ValueError:
        lg["bare_estimator_rejected"] = True
    lg["group_cv"] = type(g.get_group_cv()).__name__
    lg["passed"] = (lg["overlap_raises"] and lg["disjoint_passes"] and lg["auc_alert_ok"]
                    and lg["bare_estimator_rejected"] and lg["group_cv"] == "StratifiedGroupKFold")
except Exception as e:
    lg["passed"] = False; lg["error"] = f"{type(e).__name__}: {e}"
res["leakage_guard"] = lg

# 5 yaml
try:
    import yaml
    cfg = yaml.safe_load((ROOT / "configs/ibsi_mri_params.yaml").read_text())
    res["yaml_config"] = {"valid": True, "top_keys": list(cfg), "setting": cfg.get("setting")}
except Exception as e:
    res["yaml_config"] = {"valid": False, "error": str(e)}

# 6 report
REPORT.parent.mkdir(parents=True, exist_ok=True)
REPORT.write_text(json.dumps(res, indent=2, default=str))

print(f"{'CHECK':<28}{'STATUS':<8}DETAIL")
print("-" * 70)
row = lambda a, b, c: print(f"{a:<28}{('PASS' if b else 'FAIL'):<8}{c}")
row("python 3.11", res["python"]["is_3_11"], res["python"]["version"])
row("inside .venv", res["python"]["in_venv"], sys.executable)
for n, v in pk.items():
    row(n, v["status"] == "OK", v.get("version", v.get("error", ""))[:60])
h = res["hardware"]
row("CPU cores", True, h["cpu_cores"])
row("RAM (GB)", True, h["ram_gb"])
row("NVIDIA GPU/CUDA", gpu.get("nvidia_smi", False), f'{gpu.get("info")} CUDA {gpu.get("cuda_version")}')
row("leakage_guard", lg["passed"], lg.get("error", ""))
row("ibsi yaml", res["yaml_config"]["valid"], "")
print(f"\nReport: {REPORT}")
