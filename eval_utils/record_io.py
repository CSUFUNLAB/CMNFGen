"""Stream a JSON array of records without retaining the full encoded file."""
import json


def iter_json_records(path, chunk_size=65536):
    decoder = json.JSONDecoder()
    with open(path, encoding='utf-8') as handle:
        buffer, eof = '', False

        def refill():
            nonlocal buffer, eof
            chunk = handle.read(chunk_size)
            buffer += chunk
            eof = not chunk

        def skip_space():
            nonlocal buffer
            buffer = buffer.lstrip()
            while not buffer and not eof:
                refill()
                buffer = buffer.lstrip()

        skip_space()
        if not buffer.startswith('['):
            raise ValueError('Expected a JSON array of records')
        buffer = buffer[1:]
        skip_space()
        if buffer.startswith(']'):
            buffer = buffer[1:]
        else:
            while True:
                while True:
                    try:
                        record, end = decoder.raw_decode(buffer)
                        break
                    except json.JSONDecodeError:
                        if eof:
                            raise
                        refill()
                if not isinstance(record, dict):
                    raise ValueError('Each record must be a JSON object')
                yield record
                buffer = buffer[end:]
                skip_space()
                if buffer.startswith(']'):
                    buffer = buffer[1:]
                    break
                if not buffer.startswith(','):
                    raise ValueError('Expected comma or end of JSON array')
                buffer = buffer[1:]
                skip_space()
        skip_space()
        if buffer:
            raise ValueError('Unexpected data after JSON array')
