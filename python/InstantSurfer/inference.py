# ================================================================================================
#                                         Main Entrypoints
# ================================================================================================
"""The ways to run InstantSurfer.

``run``           analyses each scan in the input directory independently, writing one
                  FreeSurfer-like subject directory per scan.
``run_session``   treats the input directory as several scans of a single session: each
                  is analysed, the best three by QC are merged, and one subject directory
                  is written.
``combine_runs``  does the session merge after the fact, from the outputs ``run`` already
                  wrote for one subject, without running the networks again.

The per-scan work, the session selection/merge and the output writing they share live
in ``pipeline``.
"""

from InstantSurfer import RELEASE as VERSION, configure_cuda_allocator


##########
def setup_torch(device, threads):
    """Import torch and configure the device and thread count. Returns the thread count.

    This runs before anything else imports torch, so that CUDA_VISIBLE_DEVICES is in
    place first; that is also why the pipeline module is imported lazily below.
    """
    print('Selected device is: ' + device)
    # Has to happen before the import below: the CUDA caching allocator reads its
    # configuration from the environment as it comes up. cli.main() already called
    # this; the call is idempotent and covers callers that go straight to run().
    alloc_conf = configure_cuda_allocator()
    print('Importing Torch and setting up device, threads')
    import os, torch
    if device == 'cuda':
        if not torch.cuda.is_available():
            raise Exception('GPU not available; use --device cpu')
    else:  # device is cpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    if threads < 0:
        threads = os.cpu_count()
    torch.set_num_threads(threads)
    print('Torch will be using: ' + str(threads) + ' threads')
    if device == 'cuda':
        print('CUDA allocator config: ' + alloc_conf)
    return threads


##########
def run(inputdir, outputdir, mode, threads, device, data_dir=None):
    """Analyse each scan independently. Returns a process exit code."""

    threads = setup_torch(device, threads)

    import os
    import time
    import traceback
    import torch

    from InstantSurfer.utils import (find_input_scans, strip_image_extension, prepare_outputdirs,
                                     print_to_screen_and_file, write_qc, link_fsaverage_files)
    from InstantSurfer.resources import load_resources
    from InstantSurfer import pipeline

    inputs = find_input_scans(inputdir)
    os.makedirs(outputdir, exist_ok=True)
    names = ['IS_' + strip_image_extension(path) for path in inputs]

    print('Loading rest of packages')

    with torch.no_grad():

        # Load fsaverage, mappings/operators, and the surface + volume networks
        R = load_resources(device, data_dir)

        global_start_time = time.time()
        writer_thread = None
        max_memory_peak = max_memory_reserved = 0
        failed = []
        for i in range(len(inputs)):
            logfile = None  # so the except handler below never hits an unbound name
            scan = None
            try:
                if device == 'cuda':
                    torch.cuda.reset_peak_memory_stats()

                print(' ')
                print('Working on image ' + str(i + 1) + ' of ' + str(len(inputs)) + ': ' + names[i])
                subjectdir = os.path.join(outputdir, names[i])
                mri_dir, surf_dir, stats_dir, transform_dir, script_dir = prepare_outputdirs(subjectdir)
                logfile = os.path.join(script_dir, 'InstantSurfer.log')
                pipeline.write_log_header(logfile, VERSION, device, mode, threads)

                timer = pipeline.StageTimer(logfile)
                scan = pipeline.process_scan(inputs[i], R, mode, device, timer)

                # One scan's QC: the network's per-ROI Dice, plus the mean predicted
                # surface error over whichever hemispheres were reconstructed.
                errors = []
                if scan.has_left:
                    errors += [scan.lw_pred_err_np.mean(), scan.lp_pred_err_np.mean()]
                if scan.has_right:
                    errors += [scan.rw_pred_err_np.mean(), scan.rp_pred_err_np.mean()]
                write_qc(scan.pred_qc.detach().cpu().numpy(), os.path.join(stats_dir, 'qc.csv'),
                         surface_qc=sum(errors) / len(errors))

                writer_thread = pipeline.finalize_outputs(
                    R, mode, (mri_dir, surf_dir, stats_dir, transform_dir), scan, logfile, timer,
                    previous_writer=writer_thread)

                # Add fsaverage sphere/label links so the output resembles a FreeSurfer subject dir
                link_fsaverage_files(subjectdir, R.data_dir)
                print_to_screen_and_file(logfile, f"   Subject (in total) took: {timer.total():.4f} seconds")
                memory_peak = pipeline.peak_gpu_memory_gb(device)
                if memory_peak is not None:
                    allocated, reserved = memory_peak
                    print_to_screen_and_file(
                        logfile, f"   Peak GPU memory for this subject: {allocated:.2f} GB allocated, "
                                 f"{reserved:.2f} GB reserved")
                    max_memory_peak = max(allocated, max_memory_peak)
                    max_memory_reserved = max(reserved, max_memory_reserved)

            except Exception as e:
                msg = f"****** An unexpected error occurred: {e}\n{traceback.format_exc()}"
                print_to_screen_and_file(logfile, msg) if logfile else print(msg)
                failed.append(names[i])
                # The peak stats are reset at the top of the loop and read only on the
                # success path above, so without this the run summary is blind to exactly
                # the scan most likely to have caused a later one to run out of memory.
                memory_peak = pipeline.peak_gpu_memory_gb(device)
                if memory_peak is not None:
                    allocated, reserved = memory_peak
                    line = (f"   Peak GPU memory for this failed subject: {allocated:.2f} GB "
                            f"allocated, {reserved:.2f} GB reserved")
                    print_to_screen_and_file(logfile, line) if logfile else print(line)
                    max_memory_peak = max(allocated, max_memory_peak)
                    max_memory_reserved = max(reserved, max_memory_reserved)
                # 'scan' is None whenever process_scan itself raised, which is where the
                # scan's whole working set lives, so the release has to go through the
                # exception's traceback rather than the namespace.
                reserved_after = pipeline.release_failed_scan(scan, e)
                if reserved_after is not None:
                    line = ("   GPU memory reserved after releasing the failed subject: "
                            f"{reserved_after:.2f} GB")
                    print_to_screen_and_file(logfile, line) if logfile else print(line)

    print(' ')
    if failed:
        print(f'WARNING: {len(failed)} of {len(inputs)} images failed: ' + ', '.join(failed))
    else:
        print('All done, waiting for results of final image to get written do disk')

    if writer_thread:
        writer_thread.join()

    print(f"Elapsed time since beginning of loop using time.time(): {(time.time() - global_start_time):.4f} seconds")
    print(f"Maximum peak of GPU memory: {max_memory_peak:.2f} GB allocated, "
          f"{max_memory_reserved:.2f} GB reserved")
    print(f"Maximum peak of allocated CPU memory: {pipeline.peak_cpu_memory_gb():.2f} GB")
    print(' ')
    return 1 if failed else 0


##########
def run_session(inputdir, outputdir, mode, threads, device, data_dir=None):
    """Merge several scans of one session into a single output. Returns an exit code."""

    if mode != 'invivo':
        raise Exception('The subject mode is only for in vivo data, i.e., mode = invivo')

    threads = setup_torch(device, threads)

    import os
    import time
    import traceback
    import torch

    from InstantSurfer.utils import (find_input_scans, strip_image_extension, prepare_outputdirs,
                                     print_to_screen_and_file)
    from InstantSurfer.resources import load_resources
    from InstantSurfer import pipeline

    inputs = find_input_scans(inputdir)
    os.makedirs(outputdir, exist_ok=True)

    print('Loading rest of packages')
    global_start_time = time.time()

    with torch.no_grad():

        # Load fsaverage, mappings/operators, and the surface + volume networks
        R = load_resources(device, data_dir)

        # Keeps the best solutions
        sel = pipeline.SessionSelector(device)

        max_memory_peak = max_memory_reserved = 0
        mri_dir, surf_dir, stats_dir, transform_dir, script_dir = prepare_outputdirs(outputdir)
        logfile = os.path.join(script_dir, 'InstantSurfer_session.log')
        pipeline.write_log_header(logfile, VERSION, device, mode, threads,
                                  extra_lines=['Number of input files is: ' + str(len(inputs))])

        failed = []
        for i in range(len(inputs)):
            scan = None
            try:
                if device == 'cuda':
                    torch.cuda.reset_peak_memory_stats()

                print(' ')
                name = strip_image_extension(inputs[i])
                print_to_screen_and_file(
                    logfile, '*** Working on image ' + str(i + 1) + ' of ' + str(len(inputs)) + ': ' + name + '***')

                timer = pipeline.StageTimer(logfile)
                scan = pipeline.process_scan(inputs[i], R, mode, device, timer)
                sel.offer(name, scan, logfile, device)

                print_to_screen_and_file(logfile, f"   Image (in total) took: {timer.total():.4f} seconds")
                memory_peak = pipeline.peak_gpu_memory_gb(device)
                if memory_peak is not None:
                    allocated, reserved = memory_peak
                    print_to_screen_and_file(
                        logfile, f"   Peak GPU memory for this image: {allocated:.2f} GB allocated, "
                                 f"{reserved:.2f} GB reserved")
                    max_memory_peak = max(allocated, max_memory_peak)
                    max_memory_reserved = max(reserved, max_memory_reserved)

                # Only the surfaces and the copies stashed by the selector outlive this
                # scan; it holds its own references, so clearing here is safe.
                pipeline.release_scan_tensors(scan)

            except Exception as e:
                print_to_screen_and_file(logfile, f"****** An unexpected error occurred: {e}\n{traceback.format_exc()}")
                failed.append(strip_image_extension(inputs[i]))
                # See the matching handler in run(): the peak is otherwise never reported
                # for a failed image, and 'scan' is None for anything process_scan raised,
                # so the release has to reach the working set through the traceback.
                memory_peak = pipeline.peak_gpu_memory_gb(device)
                if memory_peak is not None:
                    allocated, reserved = memory_peak
                    print_to_screen_and_file(
                        logfile, f"   Peak GPU memory for this failed image: {allocated:.2f} GB "
                                 f"allocated, {reserved:.2f} GB reserved")
                    max_memory_peak = max(allocated, max_memory_peak)
                    max_memory_reserved = max(reserved, max_memory_reserved)
                reserved_after = pipeline.release_failed_scan(scan, e)  # 'seg' is in _SCAN_TENSOR_FIELDS
                if reserved_after is not None:
                    print_to_screen_and_file(
                        logfile, "   GPU memory reserved after releasing the failed image: "
                                 f"{reserved_after:.2f} GB")

        ######################### time to blend the best estimates

        if failed:
            print_to_screen_and_file(logfile, f'WARNING: {len(failed)} of {len(inputs)} images failed and will not '
                                              'contribute to the merged output: ' + ', '.join(failed))
        # Clear the biggest chunks of memory first. These have to go through R, which is
        # what actually holds them; dropping a local alias would free nothing.
        R.surf_model = R.vol_nets = None
        torch.cuda.empty_cache()

        pipeline.merge_session(R, sel, mode, (mri_dir, surf_dir, stats_dir, transform_dir),
                               outputdir, logfile, device)

        print(' ')
        print_to_screen_and_file(logfile, f"Elapsed time in total: {(time.time() - global_start_time):.4f} seconds")
        print_to_screen_and_file(logfile, f"Maximum peak of GPU memory: {max_memory_peak:.2f} GB allocated, "
                                          f"{max_memory_reserved:.2f} GB reserved")
        print_to_screen_and_file(logfile, f"Maximum peak of allocated CPU memory: {pipeline.peak_cpu_memory_gb():.2f} GB")
        print(' ')

        return 0


##########
def combine_runs(subjectdir, threads, device, data_dir=None):
    """Merge finished ``run`` outputs of one subject, as ``run_session`` would. Returns an exit code.

    Every run output found below `subjectdir` is read back from disk, so no network is
    run; the result goes to ``<subjectdir>/IS_session``. Runs do not save the soft
    segmentations or the raw atlas coordinates the session merge uses, so these are
    rebuilt from the saved files (see ``pipeline.load_run_output``), and the result
    approximates, rather than reproduces, running ``session`` on the same scans.
    """

    threads = setup_torch(device, threads)

    import os
    import time
    import traceback
    import torch

    from InstantSurfer.utils import (find_run_outputs, run_output_name, prepare_outputdirs,
                                     print_to_screen_and_file, COMBINED_RUNS_DIRNAME)
    from InstantSurfer.resources import load_resources
    from InstantSurfer import pipeline

    mode = 'invivo'
    runs = find_run_outputs(subjectdir)
    outputdir = os.path.join(subjectdir, COMBINED_RUNS_DIRNAME)
    global_start_time = time.time()

    with torch.no_grad():

        # Everything but the networks: nothing is inferred here
        R = load_resources(device, data_dir, load_networks=False)
        sel = pipeline.SessionSelector(device)

        mri_dir, surf_dir, stats_dir, transform_dir, script_dir = prepare_outputdirs(outputdir)
        logfile = os.path.join(script_dir, 'InstantSurfer_combine.log')
        pipeline.write_log_header(
            logfile, VERSION, device, mode, threads,
            extra_lines=['Combining existing run outputs (approximates the session mode; '
                         'soft segmentations and atlas coordinates are rebuilt from the saved files)',
                         'Number of run outputs is: ' + str(len(runs))]
                        + ['   ' + run for run in runs])

        failed = []
        for i, rundir in enumerate(runs):
            scan = None
            try:
                print(' ')
                name = run_output_name(rundir)
                print_to_screen_and_file(
                    logfile, '*** Reading run ' + str(i + 1) + ' of ' + str(len(runs)) + ': ' + name + '***')
                timer = pipeline.StageTimer(logfile)
                scan = pipeline.load_run_output(rundir, R, device)
                timer.lap("Read run output")
                sel.offer(name, scan, logfile, device)
                pipeline.release_scan_tensors(scan)
            except Exception as e:
                print_to_screen_and_file(logfile, f"****** An unexpected error occurred: {e}\n{traceback.format_exc()}")
                failed.append(run_output_name(rundir))
                pipeline.release_failed_scan(scan, e)

        if failed:
            print_to_screen_and_file(logfile, f'WARNING: {len(failed)} of {len(runs)} runs failed and will not '
                                              'contribute to the merged output: ' + ', '.join(failed))

        pipeline.merge_session(R, sel, mode, (mri_dir, surf_dir, stats_dir, transform_dir),
                               outputdir, logfile, device)

        print(' ')
        print_to_screen_and_file(logfile, f"Elapsed time in total: {(time.time() - global_start_time):.4f} seconds")
        print_to_screen_and_file(logfile, f"Maximum peak of allocated CPU memory: {pipeline.peak_cpu_memory_gb():.2f} GB")
        print_to_screen_and_file(logfile, 'Combined output written to ' + outputdir)
        print(' ')

        return 0


# Backwards-compatible alias for the original module-level entry point.
main = run


# execute script
if __name__ == '__main__':
    from InstantSurfer.cli import main as cli_main
    cli_main(['run'])
