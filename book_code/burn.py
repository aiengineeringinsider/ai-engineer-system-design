def burn_rate(bad: int, total: int, slo: float) -> float:
    """1.0 uses the full error budget exactly at the end of the period."""
    return (bad / total) / (1 - slo) if total else 0.0

def should_page(hour: tuple[int, int], five_minutes: tuple[int, int], slo: float) -> bool:
    # The long window shows importance. The short one shows that it is still active.
    return burn_rate(*hour, slo) > 14.4 and burn_rate(*five_minutes, slo) > 14.4
