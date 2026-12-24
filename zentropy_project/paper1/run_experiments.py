"""Run the paper-1 experiments: easy_v1 + corr_v1, versions A and B."""

from paper1 import make_corr_windows, make_windows, run_baselines


def main():
    make_windows.main()
    make_corr_windows.main()
    run_baselines.main()


if __name__ == "__main__":
    main()
