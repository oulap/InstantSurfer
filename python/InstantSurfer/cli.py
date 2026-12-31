"""Command line interface for InstantSurfer.

Exposes a single ``instantsurfer`` command with two subcommands:

    instantsurfer run     ... analyze each scan in a directory independently
    instantsurfer session ... merge same-session scans into one output
                              (or, with --combine_runs, merge existing run outputs)
"""

import argparse

from InstantSurfer import __version__, RELEASE, configure_cuda_allocator

VALID_MODES = ('invivo', 'exvivo', 'cerebrum', 'left-hemi', 'right-hemi')
VALID_DEVICES = ('cpu', 'cuda')


def _add_common_arguments(parser, include_mode, io_required=True):
    suffix = " (required)" if io_required else ""
    parser.add_argument("--i", dest="inputdir", type=str, required=io_required,
                        help="Input directory with .nii/.nii.gz/.mgz/.mgh scans" + suffix)
    parser.add_argument("--o", dest="outputdir", type=str, required=io_required,
                        help="Output (subjects) directory" + suffix)
    if include_mode:
        parser.add_argument("--mode", type=str, default='invivo', choices=VALID_MODES,
                            help="Anatomy mode (default: invivo)")
    parser.add_argument("--threads", type=int, default=-1,
                        help="Number of CPU threads; use -1 for all cores (default)")
    parser.add_argument("--device", type=str, default='cuda', choices=VALID_DEVICES,
                        help="Device: cpu or cuda (default: cuda)")
    parser.add_argument("--data-dir", dest="data_dir", type=str, default=None,
                        help="Path to the data_v1.0 directory. Overrides INSTANTSURFER_DATA_DIR "
                             "and the download cache.")


def build_parser():
    parser = argparse.ArgumentParser(prog="instantsurfer", description="InstantSurfer")
    parser.add_argument("--version", action="version",
                        version=RELEASE + " (" + __version__ + ")")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run", help="Analyze each scan in the input directory independently")
    _add_common_arguments(run_parser, include_mode=True)

    session_parser = subparsers.add_parser(
        "session", help="Merge same-session scans into a single output (invivo only)")
    _add_common_arguments(session_parser, include_mode=False, io_required=False)
    session_parser.add_argument(
        "--combine_runs", dest="combine_runs", type=str, default=None, metavar="SUBJECT_DIR",
        help="Instead of --i/--o: merge the outputs of earlier 'instantsurfer run' calls found "
             "under SUBJECT_DIR into SUBJECT_DIR/IS_session, without re-running the networks. "
             "The result approximates running 'session' on the same scans.")

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "session":
        if args.combine_runs is not None:
            if args.inputdir is not None or args.outputdir is not None:
                parser.error("session: --combine_runs cannot be combined with --i/--o")
        elif args.inputdir is None or args.outputdir is None:
            parser.error("session: either --i and --o, or --combine_runs, is required")

    # Before the lazy imports below pull torch in -- the CUDA allocator reads its
    # configuration from the environment as it comes up.
    configure_cuda_allocator()

    if args.command == "run":
        from InstantSurfer.inference import run
        return run(args.inputdir, args.outputdir, args.mode, args.threads, args.device, args.data_dir)
    elif args.command == "session" and args.combine_runs is not None:
        from InstantSurfer.inference import combine_runs
        return combine_runs(args.combine_runs, args.threads, args.device, args.data_dir)
    elif args.command == "session":
        from InstantSurfer.inference import run_session
        return run_session(args.inputdir, args.outputdir, 'invivo', args.threads, args.device, args.data_dir)


if __name__ == '__main__':
    main()
