function E = device_rollout(theta, D, o)
%DEVICE_ROLLOUT  The model on gpuArray data for a whole generation, without a compiled kernel.
%
%   E = cfm.device_rollout(theta, D, o)      theta is d x P, E is P x N
%
%   The same equations as cfm.idm and cfm.gipps over every candidate and every event at once, so one call
%   carries the generation as the compiled kernel carries it. The error is accumulated inside the frame
%   loop; no trajectory is kept and no second pass runs.
%
%   The Gipps model reads a history whose depth is the reaction time, and that depth differs between
%   candidates. The loop therefore keeps the last frames in a ring buffer and gathers, per candidate, the
%   frame the candidate reads at that step, so one candidate per frame is not needed.

    persistent cache
    single_prec = strcmpi(o.precision, 'single');
    key = sprintf('%s-%d-%d-%d', D.name, D.N, D.T, single_prec);
    if isempty(cache) || ~strcmp(cache.key, key)
        % the arithmetic runs in the precision of the configuration, as the compiled kernel does
        cast = @(x) x;
        if single_prec, cast = @(x) single(x); end
        cache = struct('key', key, 'space', gpuArray(cast(D.space)), 'evSpd', gpuArray(cast(D.evSpd)), ...
                       'lvSpd', gpuArray(cast(D.lvSpd)), 'len', gpuArray(D.len(:)));
    end
    theta = cast_theta(theta, single_prec);

    P = size(theta, 2);
    Dg = struct('space', cache.space, 'evSpd', cache.evSpd, 'lvSpd', cache.lvSpd, ...
                'len', cache.len, 'N', D.N, 'T', D.T, 'dt', D.dt, 'name', D.name);

    switch lower(o.model)
        case 'idm',   E = idm_device(theta, Dg, D.dt, P);
        case 'gipps', E = gipps_device(theta, Dg, D.dt, P);
        otherwise, error('rollout:model', 'unknown model %s', o.model);
    end
end

function E = idm_device(theta, D, dt, P)
%IDM_DEVICE  cfm.idm over P candidates and N events, error accumulated per frame.
    N = D.N; T = D.T;
    v0 = theta(1, :).'; Th = theta(2, :).'; am = theta(3, :).';
    bb = theta(4, :).'; de = theta(5, :).'; s0 = theta(6, :).';

    s = repmat(D.space(:, 1).', P, 1);
    v = repmat(D.evSpd(:, 1).', P, 1);
    dv = repmat(D.lvSpd(:, 1).', P, 1) - v;
    sab = sqrt(am .* bb);

    acc = zeros(P, N, 'like', s);
    cnt = ones(P, N, 'like', s);
    s_end = s;
    bad = zeros(P, N, 'like', s) > 0;

    for t = 2:T
        sstar = max(0, Th .* v - v .* dv ./ (2 * sab)) + s0;
        a_t = am .* (1 - (v ./ v0) .^ de - (sstar ./ s) .^ 2);
        vn = max(0, v + a_t * dt);
        dvn = repmat(D.lvSpd(:, t).', P, 1) - vn;
        sn = s + dt .* (dv + dvn) / 2;

        m = (t <= D.len).';
        d = sn - repmat(D.space(:, t).', P, 1);
        acc = acc + m .* d .^ 2;
        cnt = cnt + m;
        s_end = m .* sn + (~m) .* s_end;
        bad = bad | (m & (~isfinite(sn) | sn <= 0));

        s = sn; v = vn; dv = dvn;
    end

    E = acc ./ max(cnt, 1);
    E(bad | cnt == 0) = 1e6;
end

function E = gipps_device(theta, D, dt, P)
%GIPPS_DEVICE  cfm.gipps over P candidates and N events, with a per-candidate history depth.
    N = D.N; T = D.T;
    a_n = theta(1, :).'; b_n = theta(2, :).'; S_n1 = theta(3, :).';
    b = theta(4, :).'; V_0 = theta(5, :).'; tau = theta(6, :).';

    lag = min(max(1, ceil(tau / dt)), T - 1);     % frames each candidate reads from the record
    L = min(T - 1, max(lag));                      % ring buffer depth needed by the generation

    ringS = zeros(P, N, L, 'like', D.space);
    ringV = zeros(P, N, L, 'like', D.space);

    s = repmat(D.space(:, 1).', P, 1);
    v = repmat(D.evSpd(:, 1).', P, 1);
    ringS(:, :, 1) = s; ringV(:, :, 1) = v;

    rows = repmat((1:P).', 1, N);

    acc = zeros(P, N, 'like', s);
    cnt = zeros(P, N, 'like', s);
    s_end = s;
    bad = zeros(P, N, 'like', s) > 0;

    for t = 2:T
        % frames before the candidate's own start are the record, not a simulation
        started = (t > lag);
        s = started .* s + (~started) .* repmat(D.space(:, t).', P, 1);
        v = started .* v + (~started) .* repmat(D.evSpd(:, t).', P, 1);

        % the frame each candidate reads: t - lag, taken from the ring buffer
        h = t - lag;
        slot = mod(h - 1, L) + 1;
        idx = sub2ind([P N L], rows, repmat(1:N, P, 1), repmat(slot, 1, N));

        s_d = ringS(idx);
        v_d = ringV(idx);
        idx_lv = (max(h, 1) - 1) * N + repmat(1:N, P, 1);
        lv_d = D.lvSpd(idx_lv);

        v_free = v_d + 2.5 .* a_n .* tau .* (1 - v_d ./ V_0) .* sqrt(max(0.025 + v_d ./ V_0, 0));
        disc = max(b_n .^ 2 .* tau .^ 2 + b_n .* (2 * (s_d - S_n1) - v_d .* tau + lv_d .^ 2 ./ b), 0);
        v_new = max(0, min(v_free, -b_n .* tau + sqrt(disc)));

        rel_now = repmat(D.lvSpd(:, max(t - 1, 1)).', P, 1) - v;
        v_lead = repmat(D.lvSpd(:, t).', P, 1);
        s_new = s + dt * (rel_now + (v_lead - v_new)) / 2;

        v = started .* v_new + (~started) .* v;
        s = started .* s_new + (~started) .* s;

        ringS(:, :, mod(t - 1, L) + 1) = s;
        ringV(:, :, mod(t - 1, L) + 1) = v;

        m = started & (t <= D.len).';
        d = s - repmat(D.space(:, t).', P, 1);
        acc = acc + m .* d .^ 2;
        cnt = cnt + m;
        s_end = m .* s + (~m) .* s_end;
        bad = bad | (m & (~isfinite(s) | s <= 0));
    end

    E = acc ./ max(cnt, 1);
    E(bad | cnt == 0) = 1e6;
end

function t = cast_theta(theta, single_prec)
%CAST_THETA  The candidate matrix in the precision of the configuration.
    if single_prec
        t = single(theta);
    else
        t = theta;
    end
end
