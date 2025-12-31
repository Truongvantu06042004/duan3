import argparse
import csv
import os
import sys
import tempfile
import zipfile
from statistics import NormalDist
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import tensorflow as tf

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PBL3_ROOT = os.path.normpath(os.path.join(THIS_DIR, ".."))
for p in (THIS_DIR, PBL3_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from baseline_fds import run_fds_episode  # noqa: E402
from pbl3_shared.env_sumo_cells import SumoTLEnvCells  # noqa: E402
from pbl3_shared.sumo_lane_cells import (  # noqa: E402
    load_experiment_config,
    read_sumocfg,
    resolve_config_paths,
    resolve_path,
)
from tools.gen_routes import build_turn_map_from_net, generate_routes_file, read_net_from_sumocfg  # noqa: E402


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def write_csv(path: str, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key in seen:
                continue
            seen.add(key)
            fieldnames.append(key)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def paired_left_ttest(diffs: List[float]) -> Dict[str, float]:
    n = int(len(diffs))
    if n == 0:
        return {"n": 0.0}
    diffs_arr = np.array(diffs, dtype=np.float64)
    mean = float(np.mean(diffs_arr))
    std = float(np.std(diffs_arr, ddof=1)) if n > 1 else 0.0
    sem = float(std / np.sqrt(n)) if n > 0 else 0.0
    t_score = float(mean / sem) if sem > 0 else float("-inf" if mean < 0 else ("inf" if mean > 0 else 0.0))
    p_left = float(NormalDist().cdf(t_score))
    try:
        from scipy import stats  # type: ignore

        if n > 1 and std > 0.0:
            p_left = float(stats.t.cdf(t_score, df=n - 1))
    except Exception:
        pass
    return {"n": float(n), "mean_diff": mean, "std_diff": std, "t_score": t_score, "p_value": p_left}


def run_dqn_episode(env: SumoTLEnvCells, model: tf.keras.Model) -> Dict[str, float]:
    obs = env.reset()
    done = False
    sum_neg_reward = 0.0
    vqs = 0.0
    w_t = 0.0
    while not done:
        q = model.predict(obs[None, :], verbose=0)[0]
        action = int(np.argmax(q))
        obs, reward, done, info = env.step(action)
        if reward < 0:
            sum_neg_reward += float(reward)
        vqs = float(info.get("vqs", vqs))
        w_t = float(info.get("w_t", w_t))
    return {"nwt": float(sum_neg_reward), "nwt_abs": float(abs(sum_neg_reward)), "vqs": float(vqs), "w_t": float(w_t)}


def load_ddqn_model(ddqn_path: str, config: Dict[str, object]) -> tf.keras.Model:
    try:
        return tf.keras.models.load_model(ddqn_path)
    except Exception:
        pass
    try:
        return tf.keras.models.load_model(ddqn_path, safe_mode=False)
    except Exception:
        pass

    from pbl3_ddqn.model_ddqn import build_dueling_q_model  # noqa: E402

    dqn_cfg = config.get("dqn", {}) if isinstance(config, dict) else {}
    hidden_sizes = dqn_cfg.get("hidden_sizes", [400, 400])
    lr = float(dqn_cfg.get("lr", 0.001))
    model = build_dueling_q_model(state_dim=80, num_actions=4, hidden_sizes=hidden_sizes, lr=lr)

    with zipfile.ZipFile(ddqn_path) as zf:
        if "model.weights.h5" not in zf.namelist():
            raise RuntimeError("DDQN .keras file missing model.weights.h5")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".h5") as tmp:
            tmp.write(zf.read("model.weights.h5"))
            tmp_path = tmp.name
    try:
        import h5py

        with h5py.File(tmp_path, "r") as handle:
            groups = [k for k in handle.keys() if k.startswith("_layer_checkpoint_dependencies\\dense")]

            def _group_key(name: str) -> int:
                if name.endswith("dense"):
                    return 0
                suffix = name.split("_")[-1]
                return int(suffix) if suffix.isdigit() else 0

            groups = sorted(groups, key=_group_key)
            dense_layers = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Dense)]
            if len(dense_layers) != len(groups):
                raise RuntimeError(f"DDQN weight mismatch: {len(groups)} groups vs {len(dense_layers)} dense layers")
            for layer, gname in zip(dense_layers, groups):
                vars_group = handle[gname]["vars"]
                weight_keys = sorted(vars_group.keys(), key=lambda k: int(k))
                weights = [vars_group[k][...] for k in weight_keys]
                layer.set_weights(weights)
    finally:
        os.remove(tmp_path)
    return model


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate FDS vs Adaptive policy using experiment_config.yaml.")
    p.add_argument("--config", default=os.path.join(PBL3_ROOT, "experiment_config.yaml"))
    p.add_argument("--model", required=True, help="Path to trained .keras model")
    p.add_argument("--model-ddqn", default="", help="Optional DDQN .keras model (compare FDS vs DQN vs DDQN)")
    p.add_argument("--gui", type=int, default=0)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    config = load_experiment_config(args.config)
    paths = resolve_config_paths(args.config, config)

    exp = config.get("experiment", {})
    traffic = config.get("traffic", {})
    actions = config.get("actions", {})
    timing = config.get("timing", {})
    paths_cfg = config.get("paths", {})

    sumocfg = paths["sumocfg"]
    tls_id = paths["tls_id"]
    sim_seconds = int(exp.get("sim_seconds", 5400))
    eval_sims = int(exp.get("eval_sims", 100))

    action_phase_indices = actions.get("action_phase_indices", [0, 2, 4, 6])
    depart_lane = str(traffic.get("depart_lane", "best"))
    depart_speed = str(traffic.get("eval_depart_speed", "auto"))

    results_dir = resolve_path(args.config, str(paths_cfg.get("results_dir", "results")))
    routes_root = resolve_path(args.config, str(paths_cfg.get("routes_dir", "results/routes")))
    eval_dir = ensure_dir(os.path.join(results_dir, "eval"))
    routes_eval_dir = ensure_dir(os.path.join(routes_root, "eval"))

    model_path = args.model.strip()
    model_path = os.path.abspath(model_path)
    if not os.path.isfile(model_path):
        raise RuntimeError(f"Model not found: {model_path}")
    model = tf.keras.models.load_model(model_path)

    model_ddqn = None
    if args.model_ddqn:
        ddqn_path = os.path.abspath(args.model_ddqn.strip())
        if not os.path.isfile(ddqn_path):
            raise RuntimeError(f"DDQN model not found: {ddqn_path}")
        model_ddqn = load_ddqn_model(ddqn_path, config)

    net_file = read_net_from_sumocfg(sumocfg)
    turn_map = build_turn_map_from_net(net_file=net_file, tls_id=tls_id)

    # Phase semantics verification (required, live via TraCI)
    env_check = SumoTLEnvCells(
        sumocfg=sumocfg,
        tls_id=tls_id,
        seed=0,
        gui=bool(args.gui),
        sim_seconds=sim_seconds,
        num_cells=10,
        action_phase_indices=action_phase_indices,
        timing_mode=str(timing.get("mode_timing", "KEEP_TLS_NATIVE")),
        green_step=int(timing.get("green_step", 10)),
        yellow_time=int(timing.get("yellow_time", 4)),
    )
    try:
        env_check.reset()
        report = env_check.verify_phase_semantics_live()
        print("phase_semantics_ok:", report.ok)
        for issue in report.issues:
            print("ISSUE:", issue)
        for warn in report.warnings:
            print("WARN:", warn)
        if not report.ok:
            raise RuntimeError("Phase semantics verification failed. Fix TLS program before evaluation.")
    finally:
        env_check.close()

    seeds = list(range(eval_sims))

    rows: List[Dict[str, object]] = []
    fds_nwt_abs: List[float] = []
    adap_nwt_abs: List[float] = []
    fds_vqs: List[float] = []
    adap_vqs: List[float] = []
    ddqn_nwt_abs: List[float] = []
    ddqn_vqs: List[float] = []

    for seed in seeds:
        route_path = os.path.join(routes_eval_dir, f"routes_seed{int(seed)}.rou.xml")
        if not os.path.isfile(route_path):
            generate_routes_file(
                out_route_file=route_path,
                seed=int(seed),
                turns=turn_map,
                n_vehicles=int(exp.get("vehicles", 1000)),
                end=int(sim_seconds),
                weibull_shape=float(traffic.get("weibull_shape", 2.0)),
                straight_ratio=float(traffic.get("straight_ratio", 0.75)),
                turn_ratio=float(traffic.get("turn_ratio", 0.25)),
                uturn_ratio=float(traffic.get("uturn_ratio", 0.0)),
                allow_uturn=bool(traffic.get("allow_uturn", False)),
                depart_lane=str(depart_lane),
                depart_speed=str(depart_speed),
                vehicle_prefix="veh",
            )

        env_fds = SumoTLEnvCells(
            sumocfg=sumocfg,
            tls_id=tls_id,
            seed=int(seed),
            gui=bool(args.gui),
            sim_seconds=sim_seconds,
            num_cells=10,
            action_phase_indices=action_phase_indices,
            timing_mode=str(timing.get("mode_timing", "KEEP_TLS_NATIVE")),
            green_step=int(timing.get("green_step", 10)),
            yellow_time=int(timing.get("yellow_time", 4)),
            route_files=[route_path],
        )
        env_dqn = SumoTLEnvCells(
            sumocfg=sumocfg,
            tls_id=tls_id,
            seed=int(seed),
            gui=bool(args.gui),
            sim_seconds=sim_seconds,
            num_cells=10,
            action_phase_indices=action_phase_indices,
            timing_mode=str(timing.get("mode_timing", "KEEP_TLS_NATIVE")),
            green_step=int(timing.get("green_step", 10)),
            yellow_time=int(timing.get("yellow_time", 4)),
            route_files=[route_path],
        )
        env_ddqn = None
        if model_ddqn is not None:
            env_ddqn = SumoTLEnvCells(
                sumocfg=sumocfg,
                tls_id=tls_id,
                seed=int(seed),
                gui=bool(args.gui),
                sim_seconds=sim_seconds,
                num_cells=10,
                action_phase_indices=action_phase_indices,
                timing_mode=str(timing.get("mode_timing", "KEEP_TLS_NATIVE")),
                green_step=int(timing.get("green_step", 10)),
                yellow_time=int(timing.get("yellow_time", 4)),
                route_files=[route_path],
            )

        try:
            fds_out = run_fds_episode(env_fds)
            dqn_out = run_dqn_episode(env_dqn, model)
            ddqn_out = run_dqn_episode(env_ddqn, model_ddqn) if env_ddqn is not None else None
        finally:
            env_fds.close()
            env_dqn.close()
            if env_ddqn is not None:
                env_ddqn.close()

        row = {
            "seed": int(seed),
            "fds_nwt": float(fds_out["nwt"]),
            "fds_nwt_abs": float(fds_out["nwt_abs"]),
            "fds_vqs": float(fds_out["vqs"]),
            "adap_nwt": float(dqn_out["nwt"]),
            "adap_nwt_abs": float(dqn_out["nwt_abs"]),
            "adap_vqs": float(dqn_out["vqs"]),
        }
        if ddqn_out is not None:
            row.update(
                {
                    "ddqn_nwt": float(ddqn_out["nwt"]),
                    "ddqn_nwt_abs": float(ddqn_out["nwt_abs"]),
                    "ddqn_vqs": float(ddqn_out["vqs"]),
                }
            )
        rows.append(row)

        fds_nwt_abs.append(float(fds_out["nwt_abs"]))
        adap_nwt_abs.append(float(dqn_out["nwt_abs"]))
        fds_vqs.append(float(fds_out["vqs"]))
        adap_vqs.append(float(dqn_out["vqs"]))
        if ddqn_out is not None:
            ddqn_nwt_abs.append(float(ddqn_out["nwt_abs"]))
            ddqn_vqs.append(float(ddqn_out["vqs"]))

        if ddqn_out is not None:
            print(
                f"seed={seed:03d} fds_nwt_abs={fds_out['nwt_abs']:.1f} adap_nwt_abs={dqn_out['nwt_abs']:.1f} "
                f"ddqn_nwt_abs={ddqn_out['nwt_abs']:.1f} fds_vqs={fds_out['vqs']:.1f} "
                f"adap_vqs={dqn_out['vqs']:.1f} ddqn_vqs={ddqn_out['vqs']:.1f}"
            )
        else:
            print(
                f"seed={seed:03d} fds_nwt_abs={fds_out['nwt_abs']:.1f} adap_nwt_abs={dqn_out['nwt_abs']:.1f} "
                f"fds_vqs={fds_out['vqs']:.1f} adap_vqs={dqn_out['vqs']:.1f}"
            )

    eval_csv = os.path.join(eval_dir, "eval.csv")
    write_csv(eval_csv, rows)

    diffs_nwt = [adap_nwt_abs[i] - fds_nwt_abs[i] for i in range(len(fds_nwt_abs))]
    diffs_vqs = [adap_vqs[i] - fds_vqs[i] for i in range(len(fds_vqs))]

    stats_nwt = paired_left_ttest(diffs_nwt)
    stats_vqs = paired_left_ttest(diffs_vqs)
    stats_ddqn_nwt = None
    stats_ddqn_vqs = None
    if model_ddqn is not None and ddqn_nwt_abs:
        diffs_ddqn_nwt = [ddqn_nwt_abs[i] - fds_nwt_abs[i] for i in range(len(ddqn_nwt_abs))]
        diffs_ddqn_vqs = [ddqn_vqs[i] - fds_vqs[i] for i in range(len(ddqn_vqs))]
        stats_ddqn_nwt = paired_left_ttest(diffs_ddqn_nwt)
        stats_ddqn_vqs = paired_left_ttest(diffs_ddqn_vqs)

    stats_txt = os.path.join(eval_dir, "stats.txt")
    with open(stats_txt, "w", encoding="utf-8") as handle:
        handle.write("Evaluation summary (means/std use nwt_abs and vqs)\n")
        handle.write(f"nwt_abs_fds_mean={np.mean(fds_nwt_abs):.3f} nwt_abs_fds_std={np.std(fds_nwt_abs):.3f}\n")
        handle.write(f"nwt_abs_adap_mean={np.mean(adap_nwt_abs):.3f} nwt_abs_adap_std={np.std(adap_nwt_abs):.3f}\n")
        handle.write(f"vqs_fds_mean={np.mean(fds_vqs):.3f} vqs_fds_std={np.std(fds_vqs):.3f}\n")
        handle.write(f"vqs_adap_mean={np.mean(adap_vqs):.3f} vqs_adap_std={np.std(adap_vqs):.3f}\n")
        handle.write("Paired left-tailed t-test (Adaptive - FDS): mean_diff < 0\n")
        handle.write(f"nwt_abs: {stats_nwt}\n")
        handle.write(f"vqs: {stats_vqs}\n")
        if stats_ddqn_nwt is not None and stats_ddqn_vqs is not None:
            handle.write("Paired left-tailed t-test (DDQN - FDS): mean_diff < 0\n")
            handle.write(f"nwt_abs: {stats_ddqn_nwt}\n")
            handle.write(f"vqs: {stats_ddqn_vqs}\n")

    print(f"Saved: {eval_csv}")
    print(f"Saved: {stats_txt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
