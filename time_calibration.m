function out = time_calibration(train_set, model, reps, cfg)
%TIME_CALIBRATION  Time one calibration with the protocol the paper uses.
%
%   out = time_calibration('ngsim_train', 'idm')
%   out = time_calibration('highd_train', 'gipps', 10, struct('device', 'cpu'))
%
%   One calibration is the whole call: the event set is loaded, the kernels are ensured, a candidate is
%   evaluated once without the clock, the search runs, and the returned candidate is scored. The clock
%   therefore covers the load, the warm-up, the search and the scoring, which is what a user waits for.
%
%   The protocol: reps repetitions in one session, first one included, and the median reported together
%   with the minimum, the maximum and the interquartile range. A run of one session on one machine is
%   the unit of comparison, so a table needs the host, the repetitions and the median.
%
%   out fields: reps, t (the vector), median, min, max, iqr, rmse, theta, n_eval.

    if nargin < 3 || isempty(reps), reps = 10; end
    if nargin < 4, cfg = struct(); end
    if ~isfield(cfg, 'pop'), cfg.pop = 100; end
    if ~isfield(cfg, 'gens'), cfg.gens = 100; end
    if ~isfield(cfg, 'seed'), cfg.seed = 7; end
    if ~isfield(cfg, 'device'), cfg.device = 'gpu'; end

    t = zeros(1, reps);
    theta = []; rmse = NaN; n_eval = NaN;
    for r = 1:reps
        t0 = tic;
        res = run_calibration(train_set, '', model, cfg);
        t(r) = toc(t0);
        theta = res.theta; rmse = res.train_rmse; n_eval = res.n_eval;
    end

    out = struct('reps', reps, 't', t, 'median', median(t), 'min', min(t), 'max', max(t), ...
                 'iqr', prctile(t, 75) - prctile(t, 25), 'rmse', rmse, 'theta', theta, ...
                 'n_eval', n_eval);

    fprintf('%-12s %-5s  median %6.3f s  [%6.3f, %6.3f]  iqr %5.3f  rmse %.4f  %d reps\n', ...
        train_set, model, out.median, out.min, out.max, out.iqr, out.rmse, reps);
end
