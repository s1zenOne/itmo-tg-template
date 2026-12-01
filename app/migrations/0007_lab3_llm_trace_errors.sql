ALTER TABLE lab3_trace_spans
    DROP CONSTRAINT lab3_trace_spans_error_code_check,
    ADD CONSTRAINT lab3_trace_spans_error_code_check CHECK (error_code IN (
        'invalid_route', 'invalid_result', 'unauthorized', 'unavailable', 'timeout',
        'temporary', 'permanent', 'internal_error', 'not_found', 'api_error',
        'invalid_response', 'free_pool_unavailable', 'account_quota', 'authorization',
        'request_rejected'
    ));
