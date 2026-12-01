ALTER TABLE lab3_trace_spans
    ADD COLUMN model_name TEXT
        CHECK (model_name ~ '^[A-Za-z0-9][A-Za-z0-9._-]{0,63}/[A-Za-z0-9][A-Za-z0-9._:-]{0,95}$'),
    ADD COLUMN input_tokens INTEGER CHECK (input_tokens >= 0),
    ADD COLUMN output_tokens INTEGER CHECK (output_tokens >= 0);

ALTER TABLE lab3_trace_spans
    DROP CONSTRAINT lab3_trace_spans_operation_check,
    ADD CONSTRAINT lab3_trace_spans_operation_check
        CHECK (operation IN ('request', 'route', 'execute', 'tool', 'resource', 'prepare', 'send', 'confirm', 'llm'));
