"""Replay actual stored measurements. The historical proxy output is superseded."""
if __package__:
    from .observed_panel import panel, save, group_metrics
else:
    from observed_panel import panel, save, group_metrics


if __name__ == "__main__":
    sources, rows = panel()
    save("v5_observed_thresholds.json", dict(sources=sources, rows=rows, **group_metrics(rows)))
