"""Replay actual stored measurements. The historical proxy output is superseded."""
if __package__:
    from .observed_panel import panel, save, family_analysis
else:
    from observed_panel import panel, save, family_analysis


if __name__ == "__main__":
    _, rows = panel()
    save("v5_observed_family_analysis.json", family_analysis(rows))
