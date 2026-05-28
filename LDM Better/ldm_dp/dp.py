from opacus import PrivacyEngine


def attach_privacy_engine(
    model,
    optimizer,
    data_loader,
    noise_multiplier=1.0,
    max_grad_norm=1.0,
    poisson_sampling=False,
):
    """
    Attach Opacus privacy engine to model/optimizer/data_loader.

    Returns:
        model, optimizer, data_loader, privacy_engine
    """
    privacy_engine = PrivacyEngine()

    model, optimizer, data_loader = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=data_loader,
        noise_multiplier=noise_multiplier,
        max_grad_norm=max_grad_norm,
        poisson_sampling=poisson_sampling,
    )

    return model, optimizer, data_loader, privacy_engine


def log_privacy_budget(privacy_engine, delta=1e-5):
    """
    Log and return the current privacy budget epsilon.
    """
    try:
        epsilon = privacy_engine.accountant.get_epsilon(delta=delta)
        print(f"(ε = {epsilon:.4f}, δ = {delta})")
        return epsilon
    except Exception as e:
        print(f"Failed to compute privacy budget: {e}")
        return None
