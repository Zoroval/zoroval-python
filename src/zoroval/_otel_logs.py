"""OpenTelemetry's logs API under one set of names. 1.46 made it public (`opentelemetry.logs`) and
deprecated the underscore modules, which are all that older versions have. Import this lazily: it
raises ImportError when the installed OpenTelemetry has neither."""

try:
    import opentelemetry.logs._internal as api_internal
    from opentelemetry.logs import get_logger_provider, set_logger_provider
    from opentelemetry.sdk.logs import LoggerProvider
    from opentelemetry.sdk.logs.export import BatchLogRecordProcessor, LogRecordExporter, LogRecordExportResult
except ImportError:
    import opentelemetry._logs._internal as api_internal  # type: ignore[no-redef]
    from opentelemetry._logs import get_logger_provider, set_logger_provider
    from opentelemetry.sdk._logs import LoggerProvider
    from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
    try:  # renamed before they were made public
        from opentelemetry.sdk._logs.export import LogRecordExporter, LogRecordExportResult
    except ImportError:
        from opentelemetry.sdk._logs.export import LogExporter as LogRecordExporter
        from opentelemetry.sdk._logs.export import LogExportResult as LogRecordExportResult

try:
    from opentelemetry.exporter.otlp.proto.common.log_encoder import encode_logs
except ImportError:
    from opentelemetry.exporter.otlp.proto.common._log_encoder import encode_logs

__all__ = ["BatchLogRecordProcessor", "LogRecordExportResult", "LogRecordExporter", "LoggerProvider",
           "api_internal", "encode_logs", "get_logger_provider", "set_logger_provider"]
