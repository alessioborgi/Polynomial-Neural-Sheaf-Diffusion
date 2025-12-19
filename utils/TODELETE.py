








# ----------------------------- run_exp (same behavior; extra logs only if resource_analysis=True) -----------------------------
def run_exp(args, dataset, model_cls, fold):
    # Reproducibility: re-seed per fold (does not change training logic)
    base_seed = int(args['seed'])
    fseed = fold_seed(base_seed, fold)
    deterministic = bool(args.get("deterministic", True))
    strict = truthy(os.environ.get("STRICT_DETERMINISM", "0")) or bool(args.get("strict_determinism", False))
    set_reproducible(fseed, deterministic=deterministic, strict=strict)

    resource_analysis = bool(args.get("resource_analysis", False))

    data = dataset[0]
    data = get_fixed_splits(data, args['dataset'], fold)
    data = data.to(args['device'])

    mon = None
    if resource_analysis:
        cuda_idx = device_cuda_index(args['device'])
        log_every_s = float(args.get("sys_log_every_s", 1.0))
        mon = ResourceMonitor(cuda_index=cuda_idx, log_every_s=log_every_s, disk_path=".", prefix=f"fold{fold}_sys")
        mon.start()
        atexit.register(mon.stop)

        if torch.cuda.is_available() and str(args['device']).startswith("cuda"):
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass

    model = model_cls(data.edge_index, args).to(args['device'])

    # Optional MACs proxy (one-shot) only in resource_analysis mode
    if resource_analysis:
        macs = maybe_profile_macs_torchprofile(model, data.x)
        if macs is not None:
            wandb.log({
                f"fold{fold}_macs_forward_torchprofile": float(macs),
                f"fold{fold}_flops_forward_from_macs": float(2.0 * macs),  # common convention
            })

    sheaf_learner_params, other_params = model.grouped_parameters()
    optimizer = torch.optim.Adam([
        {'params': sheaf_learner_params, 'weight_decay': args['sheaf_decay'],
         'lr': args['maps_lr'] if args['maps_lr'] is not None else args['lr']},
        {'params': other_params, 'weight_decay': args['weight_decay'], 'lr': args['lr']}
    ])

    epoch = 0
    best_val_acc = test_acc = 0
    best_val_loss = float('inf')
    best_epoch = 0
    bad_counter = 0

    # Telemetry accumulators only when resource_analysis=True
    t_fold0 = time.perf_counter()
    t_best = None
    val_acc_hist: List[float] = []
    val_loss_hist: List[float] = []
    step_times: List[float] = []
    flops_samples: List[float] = []

    profile_flops = bool(args.get("profile_flops", True)) and resource_analysis and profiler_available()
    flops_profile_epochs = int(args.get("flops_profile_epochs", 1))

    for epoch in range(args['epochs']):
        if resource_analysis:
            do_profile_now = profile_flops and (epoch < flops_profile_epochs)
            flops, step_time_s = train_step_with_optional_flops(
                enabled=profile_flops,
                device=args['device'],
                do_profile_now=do_profile_now,
                train_fn=train,
                model=model,
                optimizer=optimizer,
                data=data,
            )
            step_times.append(float(step_time_s))
            if flops is not None:
                flops_samples.append(float(flops))
        else:
            # EXACT original behavior
            train(model, optimizer, data)
            flops = None
            step_time_s = None

        [train_acc, val_acc, tmp_test_acc], preds, [train_loss, val_loss, tmp_test_loss] = test(model, data)

        # EXACT original logging behavior (kept)
        if fold == 0:
            wandb.log({
                f'fold{fold}_train_acc': train_acc,
                f'fold{fold}_train_loss': train_loss,
                f'fold{fold}_val_acc': val_acc,
                f'fold{fold}_val_loss': val_loss,
                f'fold{fold}_tmp_test_acc': tmp_test_acc,
                f'fold{fold}_tmp_test_loss': tmp_test_loss,
            }, step=epoch)

        # Extra per-epoch logs only in resource_analysis mode
        if resource_analysis:
            val_acc_hist.append(float(val_acc))
            val_loss_hist.append(float(val_loss))

            alloc_gb = reserv_gb = max_alloc_gb = max_reserv_gb = None
            if torch.cuda.is_available() and str(args['device']).startswith("cuda"):
                try:
                    torch.cuda.synchronize()
                    alloc_gb = torch.cuda.memory_allocated() / 1e9
                    reserv_gb = torch.cuda.memory_reserved() / 1e9
                    max_alloc_gb = torch.cuda.max_memory_allocated() / 1e9
                    max_reserv_gb = torch.cuda.max_memory_reserved() / 1e9
                except Exception:
                    pass

            wandb.log({
                f'fold{fold}_time_epoch_s': step_time_s,
                f'fold{fold}_flops_epoch_profiler': flops,  # may be None
                f'fold{fold}_torch_mem_alloc_gb': alloc_gb,
                f'fold{fold}_torch_mem_reserved_gb': reserv_gb,
                f'fold{fold}_torch_max_mem_alloc_gb': max_alloc_gb,
                f'fold{fold}_torch_max_mem_reserved_gb': max_reserv_gb,
            }, step=epoch)

        new_best = val_acc > best_val_acc if args['stop_strategy'] == 'acc' else val_loss < best_val_loss
        if new_best:
            best_val_acc = val_acc
            best_val_loss = val_loss
            test_acc = tmp_test_acc
            best_epoch = epoch
            bad_counter = 0
            if resource_analysis:
                t_best = time.perf_counter()
        else:
            bad_counter += 1

        if bad_counter == args['early_stopping']:
            break

    if mon is not None:
        mon.stop()

    print(f"Fold {fold} | Epochs: {epoch} | Best epoch: {best_epoch}")
    print(f"Test acc: {test_acc:.4f}")
    print(f"Best val acc: {best_val_acc:.4f}")

    if "ODE" not in args['model']:
        # Debugging for discrete models
        for i in range(len(model.sheaf_learners)):
            L_max = model.sheaf_learners[i].L.detach().max().item()
            L_min = model.sheaf_learners[i].L.detach().min().item()
            L_avg = model.sheaf_learners[i].L.detach().mean().item()
            L_abs_avg = model.sheaf_learners[i].L.detach().abs().mean().item()
            print(f"Laplacian {i}: Max: {L_max:.4f}, Min: {L_min:.4f}, Avg: {L_avg:.4f}, Abs avg: {L_abs_avg:.4f}")

        with np.printoptions(precision=3, suppress=True):
            for i in range(0, args['layers']):
                print(f"Epsilons {i}: {model.epsilons[i].detach().cpu().numpy().flatten()}")

    # EXACT original final logs (kept)
    wandb.log({'best_test_acc': test_acc, 'best_val_acc': best_val_acc, 'best_epoch': best_epoch})

    # Fold summaries only if resource_analysis=True
    if resource_analysis:
        fold_time_s = time.perf_counter() - t_fold0
        sys_agg = mon.aggregates() if mon is not None else {}

        v_acc = np.array(val_acc_hist, dtype=float) if val_acc_hist else np.array([0.0], dtype=float)
        v_loss = np.array(val_loss_hist, dtype=float) if val_loss_hist else np.array([np.inf], dtype=float)

        auc_val_acc = float(v_acc.mean())
        thr = 0.95 * float(best_val_acc) if best_val_acc > 0 else 0.0
        ep_95 = int(np.argmax(v_acc >= thr)) if np.any(v_acc >= thr) else int(len(v_acc) - 1)

        slope = 0.0
        if len(v_loss) >= 2:
            x = np.arange(len(v_loss), dtype=float)
            slope = float(np.polyfit(x, v_loss, 1)[0])

        avg_step_time_s = float(np.mean(step_times)) if step_times else None
        p95_step_time_s = float(np.percentile(np.array(step_times, dtype=float), 95)) if len(step_times) >= 2 else avg_step_time_s

        avg_flops_per_epoch = float(np.mean(flops_samples)) if flops_samples else None
        avg_gflops_per_epoch = (avg_flops_per_epoch / 1e9) if avg_flops_per_epoch is not None else None

        wandb.log({
            f'fold{fold}_seed': int(fseed),
            'deterministic_enabled': bool(deterministic),
            'strict_determinism_enabled': bool(strict),

            f'fold{fold}_fold_time_s': float(fold_time_s),
            f'fold{fold}_time_to_best_s': float((t_best - t_fold0) if t_best is not None else fold_time_s),

            f'fold{fold}_avg_step_time_s': avg_step_time_s,
            f'fold{fold}_p95_step_time_s': p95_step_time_s,
            f'fold{fold}_avg_flops_per_epoch_profiler': avg_flops_per_epoch,
            f'fold{fold}_avg_gflops_per_epoch_profiler': avg_gflops_per_epoch,

            f'fold{fold}_convergence_auc_val_acc': float(auc_val_acc),
            f'fold{fold}_convergence_epoch_to_95pct_best': int(ep_95),
            f'fold{fold}_convergence_val_loss_slope': float(slope),

            **sys_agg,
        })

    keep_running = test_acc >= args['min_acc']
    return test_acc, best_val_acc, keep_running


if __name__ == '__main__':
    parser = get_parser()
    args = parser.parse_args()

    repo = git.Repo(search_parent_directories=True)
    sha = repo.head.object.hexsha

    # ---------------- Model routing ----------------
    if args.model == 'DiagSheafODE':
        model_cls = DiagSheafDiffusion
    elif args.model == 'BundleSheafODE':
        model_cls = BundleSheafDiffusion
    elif args.model == 'GeneralSheafODE':
        model_cls = GeneralSheafDiffusion
    elif args.model in ('DiagSheafODEPolynomial', 'DiagSheafODEPoly'):
        model_cls = DiagSheafDiffusion_Polynomial
    elif args.model in ('BundleSheafODEPolynomial', 'BundleSheafODEPoly'):
        model_cls = BundleSheafDiffusion_Polynomial
    elif args.model in ('GeneralSheafODEPolynomial', 'GeneralSheafODEPoly'):
        model_cls = GeneralSheafDiffusion_Polynomial
    elif args.model == 'DiagSheaf':
        model_cls = DiscreteDiagSheafDiffusion
    elif args.model == 'BundleSheaf':
        model_cls = DiscreteBundleSheafDiffusion
    elif args.model == 'GeneralSheaf':
        model_cls = DiscreteGeneralSheafDiffusion
    elif args.model == 'DiagSheafPolynomial':
        model_cls = DiscreteDiagSheafDiffusionPolynomial
    elif args.model == 'BundleSheafPolynomial':
        model_cls = DiscreteBundleSheafDiffusionPolynomial
    elif args.model == 'GeneralSheafPolynomial':
        model_cls = DiscreteGeneralSheafDiffusionPolynomial
    else:
        raise ValueError(f'Unknown model {args.model}')

    if args.dataset == "synthetic_exp":
        dataset = get_synthetic_dataset(args.dataset, args)
    else:
        dataset = get_dataset(args.dataset)

    if args.evectors > 0:
        dataset = append_top_k_evectors(dataset, args.evectors)

    # Add extra arguments
    args.sha = sha
    args.graph_size = dataset[0].x.size(0)
    args.input_dim = dataset[0].x.shape[1]
    try:
        args.output_dim = dataset.num_classes
    except Exception:
        args.output_dim = torch.unique(dataset[0].y).shape[0]

    args.device = torch.device(f'cuda:{args.cuda}' if torch.cuda.is_available() else 'cpu')
    assert args.normalised or args.deg_normalised
    if args.sheaf_decay is None:
        args.sheaf_decay = args.weight_decay

    # Reproducibility (global)
    strict = truthy(os.environ.get("STRICT_DETERMINISM", "0")) or bool(getattr(args, "strict_determinism", False))
    set_reproducible(int(args.seed), deterministic=bool(getattr(args, "deterministic", True)), strict=bool(strict))

    results = []
    print(f"Running with wandb account: {args.entity}")
    print(args)

    wandb.init(project="Chameleon_BestResults_PolySD_vs_Standard", config=vars(args), entity=args.entity)

    # provenance for debugging
    try:
        wandb.config.update({
            "sha": sha,
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cudnn_version": torch.backends.cudnn.version(),
            "resource_analysis": bool(getattr(args, "resource_analysis", False)),
            "profiler_available": bool(profiler_available()),
        }, allow_val_change=True)
    except Exception:
        pass

    for fold in tqdm(range(args.folds)):
        test_acc, best_val_acc, keep_running = run_exp(wandb.config, dataset, model_cls, fold)
        results.append([test_acc, best_val_acc])
        if not keep_running:
            break

    test_acc_mean, val_acc_mean = np.mean(results, axis=0) * 100
    test_acc_std = np.sqrt(np.var(results, axis=0)[0]) * 100

    wandb_results = {'test_acc': test_acc_mean, 'val_acc': val_acc_mean, 'test_acc_std': test_acc_std}
    wandb.log(wandb_results)
    wandb.finish()

    model_name = args.model if args.evectors == 0 else f"{args.model}+LP{args.evectors}"
    print(f'{model_name} on {args.dataset} | SHA: {sha}')
    print(f'Test acc: {test_acc_mean:.4f} +/- {test_acc_std:.4f} | Val acc: {val_acc_mean:.4f}')
