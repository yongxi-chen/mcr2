"""Run paper-2 minimal experiment, node diagnostics, subspace data and candidate partitions."""

from paper2 import compare_partitions, diagnostics, make_subspace_data, run_baselines


def main():
    run_baselines.main()
    diagnostics.main()
    make_subspace_data.main()
    compare_partitions.main()


if __name__ == "__main__":
    main()
