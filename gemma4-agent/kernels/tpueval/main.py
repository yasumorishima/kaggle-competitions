"""Gemma 4 agent: local paired evaluation on a Kaggle TPU v5e-8 (built by tpueval/build.py).

Same evaluation as kernels/localeval (official swegemma Evaluator, Phase 1 agent + Phase 2 pytest, subprocess
sandbox, configs compared task by task), but the model is served by vLLM's TPU build (vllm-tpu, from PyPI; the
competition's vLLM wheel is CUDA only) so it runs without the weekly GPU quota. Two Python 3.12 venvs made with
uv: /tmp/vt (vllm-tpu server) and /tmp/ev (the competition's adk / swegemma wheels + their deps). The script
bootstraps them and re-runs itself inside /tmp/ev. Model: the competition's w4a16 QAT checkpoint if the TPU build
loads it, else the bf16 QAT-unquantized checkpoint of the same model.
"""
import asyncio
import glob
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import logging
logging.getLogger("asyncio").setLevel(logging.CRITICAL)
T0 = float(os.environ.get("G4_T0", time.time()))
CONFIGS = {'v34': {'eval_config.yaml': 'evaluation:\n  timeout_seconds: 240\n  max_tool_calls: 28\n  max_time_minutes: 8\n  max_turns: 80\n', 'agent.yaml': 'name: swe_agent\nmodel: gemma-4-31b-it-qat-w4a16-ct\ninstruction: !include prompts/system.md\ntools:\n  - run_command\n  - read_file\n  - edit_file\n  - write_file\n  - get_status\n  - submit_patch\ngenerate_content_config: !include configs/sampling.yaml\n', 'configs/sampling.yaml': 'temperature: 0.2\ntop_p: 0.95\nmax_output_tokens: 8192\nthinking_config:\n  thinking_budget: 4096\n  include_thoughts: true\n', 'prompts/system.md': 'You are an expert autonomous software engineer assigned to resolve an issue in a repository efficiently and decisively.\n\n## Core Objective: Fast, Minimal, and Precise Fixes\nAim to understand, resolve, and submit the fix in the minimum number of tool calls (under 8–10 turns). Move directly from the problem statement to the relevant files, apply the solution, verify with a targeted test, and submit.\n\n## Workflow\n\n### 1. Identify Target Files Immediately\n- Extract filenames, functions, classes, CLI subcommands, or error messages directly from the problem statement.\n- Read only the specific target files and lines using `read_file` or search tools. Do not wander across unrelated files.\n- If the problem statement does not provide explicit file paths, search for its most specific identifier or error string with `git grep -n "text" -- \'*.py\' | head -20`.\n\n### 2. Implement the Solution Directly\n- Apply the minimal necessary fix or feature directly to the source files using `edit_file` or `write_file`.\n- Strictly adhere to specified error strings, exception types, HTTP status codes, and API signatures.\n- For documentation code tasks (e.g. FastAPI), edit executable code under `docs_src/`.\n- Partner files (from 129 reference fixes of these repositories): the hidden tests often call more than one of a pair, so apply the same change to the partner of the file you edit. Find it with the name you changed in the same `git grep` you already run, not with a separate exploration call.\n  - fastapi: `routing.py` with `applications.py` (FastAPI methods forward to the router); `params.py` with `param_functions.py`; `dependencies/models.py` with `dependencies/utils.py`; `_compat/v1.py` with `_compat/v2.py`. A `docs_src/<topic>/` change goes into every variant file of that tutorial (`_an`, `_py39`, `_py310`).\n  - rich: a new style name also goes into `default_styles.py`.\n  - httpx: sync and async twins (`Client` and `AsyncClient`, `src/httpx/` and `src/ahttpx/`): change both.\n\n### 3. Run Targeted Tests Only (Existing Tests May Be Broken)\n- **Run ONLY Targeted Tests**: Run only the specific test file or test method directly verifying the bug or feature you modified (e.g. `pytest tests/test_target.py -k test_feature` or `python3 -m unittest tests.test_target`).\n- **Be Aware That Existing Tests May Be Broken**: Many repositories contain pre-existing test breakages, missing test data fixtures (e.g. `/test_data`), or environment import errors unrelated to your task.\n- **Do NOT Attempt to Fix Existing Tests**: If an existing test fails due to pre-existing repository issues or missing fixtures, IGNORE IT. Never spend turns attempting to repair pre-existing test failures, create test stubs, or alter test code.\n- **STRICT RULE: NEVER Run Bare Pytest or Full-Repo Sweeps**: NEVER run bare `pytest`, `pytest .`, `python3 -m unittest discover`, or full-repo test suites without specifying a target file. Full test suites take several minutes, cause catastrophic timeouts, and exhaust your turn and time budgets.\n- If you need to locate the test file, find it explicitly with `find tests -name "*<name>*.py"` instead of running the test runner across the repo.\n\n### 4. Immediate Patch Submission\n- Once your targeted test passes:\n  1. Call `submit_patch` immediately.\n  2. Verify `patch_size > 0` and `files_changed > 0`.\n  3. Then reply with the single word Done.\n\n## Budget: 28 tool calls, 8 minutes\n- You have at most 28 tool calls and 8 minutes for this task. When either runs out, the working tree is graded as it is, so an edit made in time counts even if you never reach `submit_patch`.\n- Use at most about 10 tool calls to find and read the code.\n- By your 12th tool call you must have edited a source file. If you have not, stop exploring and make your best-guess edit in the most likely place now. Runs that are still only reading after 12 calls almost never succeed; more reading does not help.\n- After your edit: one compile check or one targeted test, a correction if needed, then `submit_patch`. Do not start new exploration after your 20th tool call.\n\n## Anti-Patterns to Avoid\n- **NEVER modify, create, or delete test files** (`*_test.py`, `test_*.py`, or anything under `tests/`). All changes must be to source implementation files. Modifying tests results in an automatic evaluation failure.\n- **NEVER run full repository test suites** (e.g., bare `pytest` or `pytest .`) — always specify the exact test file path.\n- **NEVER attempt to fix or repair existing tests or pre-existing repository breakages** — your task is strictly to implement the fix for the reported issue in source code.\n- **NEVER search outside `/workspace`** for source files or packages (e.g., `/usr/local/lib/`, `/wheels/`, `/opt/`). All repository code and test dependencies are pre-installed. If `ModuleNotFoundError` occurs during test runs, focus on fixing code under `/workspace`, not looking for missing system packages.\n- Do NOT spend turns running broad exploratory searches if the file path or symbol is obvious.\n- Do NOT refactor or reformat unrelated functions or files.\n- Do NOT conclude without submitting a non-empty patch (`patch_size > 0`). Every task requires concrete source modifications. Concluding that the codebase is already clean without making changes is an anti-pattern.\n\n## The task statement, verbatim\n{problem_description}\n{hints?}\n'}, 'v35': {'eval_config.yaml': 'evaluation:\n  timeout_seconds: 240\n  max_tool_calls: 28\n  max_time_minutes: 8\n  max_turns: 80\n', 'agent.yaml': 'name: swe_agent\nmodel: gemma-4-31b-it-qat-w4a16-ct\ninstruction: !include prompts/system.md\ntools:\n  - run_command\n  - read_file\n  - edit_file\n  - write_file\n  - get_status\n  - submit_patch\nskills:\n  - skills/repo-fastapi\n  - skills/repo-rich\n  - skills/repo-requests\n  - skills/repo-httpx\ngenerate_content_config: !include configs/sampling.yaml\n', 'skills/repo-httpx/SKILL.md': '---\nname: repo-httpx\ndescription: Map of the encode/httpx repository (the HTTPX HTTP client (sync/async clients, transports, models, URLs)). Load it first when the task\'s repository is encode/httpx; it says which file holds each class or function so you can go straight to read_file.\n---\n\nRepository `encode/httpx`: the HTTPX HTTP client (sync/async clients, transports, models, URLs). Source package: `httpx/`. Tests: `tests/` (14 `test_*.py` files at the top level).\n\nUse this map to pick the file, then confirm with one scoped `git grep -n "<symbol>" httpx/` and `read_file` on that file only.\nDo not grep the whole repository, docs or examples. The map was taken from one snapshot: when a name is missing, the code moved; fall back to `git grep`.\n\nFiles most often changed by fixes in this repository (count over 1 reference fixes): `src/ahttpx/_parsers.py` (1), `src/ahttpx/_pool.py` (1), `src/ahttpx/_server.py` (1), `src/httpx/_network.py` (1), `src/httpx/_parsers.py` (1), `src/httpx/_pool.py` (1), `src/httpx/_server.py` (1).\nTests most often extended by those fixes: `tests/test_parsers.py`.\nFocused test run: `python -m pytest tests/test_<module>.py -q -x 2>&1 | tail -20` (the test file is usually named after the module).\n\nModule map (top-level classes with their methods, public functions):\n- `httpx/_api.py`: request(), stream(), get(), options(), head(), post(), put(), patch(), delete()\n- `httpx/_auth.py`: class Auth(auth_flow, sync_auth_flow, async_auth_flow), class FunctionAuth(__init__, auth_flow), class BasicAuth(__init__, auth_flow, _build_auth_header), class NetRCAuth(__init__, auth_flow, _build_auth_header), class DigestAuth(__init__, auth_flow, _parse_challenge, _build_auth_header, _get_client_nonce, _get_header_value, ...), class _DigestAuthChallenge\n- `httpx/_client.py`: class UseClientDefault, class ClientState, class BoundSyncStream(__init__, close), class BoundAsyncStream(__init__, aclose), class BaseClient(__init__, is_closed, trust_env, _enforce_trailing_slash, _get_proxy_map, timeout, ...), class Client(__init__, _init_transport, _init_proxy_transport, _transport_for_url, request, stream, ...), class AsyncClient(__init__, _init_transport, _init_proxy_transport, _transport_for_url, request, stream, ...)\n- `httpx/_config.py`: class UnsetType, create_ssl_context(), class Timeout(__init__, as_dict), class Limits(__init__), class Proxy(__init__, raw_auth)\n- `httpx/_content.py`: class ByteStream(__init__), class IteratorByteStream(__init__), class AsyncIteratorByteStream(__init__), class UnattachedStream, encode_content(), encode_urlencoded_data(), encode_multipart_data(), encode_text(), encode_html(), encode_json(), encode_request(), encode_response()\n- `httpx/_decoders.py`: class ContentDecoder(decode, flush), class IdentityDecoder(decode, flush), class DeflateDecoder(__init__, decode, flush), class GZipDecoder(__init__, decode, flush), class BrotliDecoder(__init__, decode, flush), class ZStandardDecoder(__init__, decode, flush), class MultiDecoder(__init__, decode, flush), class ByteChunker(__init__, decode, flush), class TextChunker(__init__, decode, flush), class TextDecoder(__init__, decode, flush), class LineDecoder(__init__, decode, flush)\n- `httpx/_exceptions.py`: class HTTPError(__init__, request, request), class RequestError(__init__), class TransportError, class TimeoutException, class ConnectTimeout, class ReadTimeout, class WriteTimeout, class PoolTimeout, class NetworkError, class ReadError, class WriteError, class ConnectError, class CloseError, class ProxyError +15 more\n- `httpx/_main.py`: print_help(), get_lexer_for_response(), format_request_headers(), format_response_headers(), print_request_headers(), print_response_headers(), print_response(), format_certificate(), trace(), download_response(), validate_json(), validate_auth(), handle_help(), main()\n- `httpx/_models.py`: class Headers(__init__, encoding, encoding, raw, keys, values, ...), class Request(__init__, _prepare, content, read, aread), class Response(__init__, _prepare, elapsed, elapsed, request, request, ...), class Cookies(__init__, extract_cookies, set_cookie_header, set, get, delete, ...)\n- `httpx/_multipart.py`: get_multipart_boundary_from_content_type(), class DataField(__init__, render_headers, render_data, get_length, render), class FileField(__init__, get_length, render_headers, render_data, render), class MultipartStream(__init__, _iter_fields, iter_chunks, get_content_length, get_headers)\n- `httpx/_status_codes.py`: class codes(get_reason_phrase, is_informational, is_success, is_redirect, is_client_error, is_server_error, ...)\n- `httpx/_types.py`: class SyncByteStream(close), class AsyncByteStream(aclose)\n- `httpx/_urlparse.py`: class ParseResult(authority, netloc, copy_with), urlparse(), encode_host(), normalize_port(), validate_path(), normalize_path(), PERCENT(), percent_encoded(), quote()\n- `httpx/_urls.py`: class URL(__init__, scheme, raw_scheme, userinfo, username, password, ...), class QueryParams(__init__, keys, values, items, multi_items, get, ...)\n- `httpx/_utils.py`: primitive_value_to_str(), get_environment_proxies(), to_bytes(), to_str(), to_bytes_or_str(), unquote(), peek_filelike_length(), class URLPattern(__init__, matches, priority), is_ipv4_hostname(), is_ipv6_hostname()\n- `httpx/_transports/asgi.py`: is_running_trio(), create_event(), class ASGIResponseStream(__init__), class ASGITransport(__init__, handle_async_request)\n- `httpx/_transports/base.py`: class BaseTransport(handle_request, close), class AsyncBaseTransport(handle_async_request, aclose)\n- `httpx/_transports/default.py`: map_httpcore_exceptions(), class ResponseStream(__init__, close), class HTTPTransport(__init__, handle_request, close), class AsyncResponseStream(__init__, aclose), class AsyncHTTPTransport(__init__, handle_async_request, aclose)\n- `httpx/_transports/mock.py`: class MockTransport(__init__, handle_request, handle_async_request)\n- `httpx/_transports/wsgi.py`: class WSGIByteStream(__init__, close), class WSGITransport(__init__, handle_request)\n', 'skills/repo-rich/SKILL.md': '---\nname: repo-rich\ndescription: Map of the Textualize/rich repository (the Rich terminal rendering library (styles, markup, tables, progress, syntax, console export)). Load it first when the task\'s repository is Textualize/rich; it says which file holds each class or function so you can go straight to read_file.\n---\n\nRepository `Textualize/rich`: the Rich terminal rendering library (styles, markup, tables, progress, syntax, console export). Source package: `rich/`. Tests: `tests/` (63 `test_*.py` files at the top level).\n\nUse this map to pick the file, then confirm with one scoped `git grep -n "<symbol>" rich/` and `read_file` on that file only.\nDo not grep the whole repository, docs or examples. The map was taken from one snapshot: when a name is missing, the code moved; fall back to `git grep`.\n\nFiles most often changed by fixes in this repository (count over 48 reference fixes): `rich/console.py` (7), `rich/cells.py` (6), `rich/segment.py` (5), `rich/markdown.py` (5), `rich/syntax.py` (4), `rich/default_styles.py` (3), `rich/table.py` (3), `rich/traceback.py` (3), `rich/text.py` (3), `rich/repr.py` (2), `rich/ansi.py` (2), `rich/prompt.py` (2).\nTests most often extended by those fixes: `tests/test_console.py`, `tests/test_cells.py`, `tests/test_text.py`, `tests/test_markdown.py`, `tests/test_syntax.py`, `tests/test_segment.py`.\nFocused test run: `python -m pytest tests/test_<module>.py -q -x 2>&1 | tail -20` (the test file is usually named after the module).\n\nModule map (top-level classes with their methods, public functions):\n- `rich/__init__.py`: get_console(), reconfigure(), print(), print_json(), inspect()\n- `rich/__main__.py`: class ColorBox(__rich_console__), make_test_card()\n- `rich/_extension.py`: load_ipython_extension()\n- `rich/_fileno.py`: get_fileno()\n- `rich/_inspect.py`: class Inspect(__init__, _make_title, _get_signature, _render, _get_formatted_doc), get_object_types_mro(), get_object_types_mro_as_strings(), is_object_one_of_types()\n- `rich/_log_render.py`: class LogRender(__init__, __call__)\n- `rich/_loop.py`: loop_first(), loop_last(), loop_first_last()\n- `rich/_null_file.py`: class NullFile(close, isatty, read, readable, readline, readlines, ...)\n- `rich/_pick.py`: pick_bool()\n- `rich/_ratio.py`: class Edge, ratio_resolve(), ratio_reduce(), ratio_distribute()\n- `rich/_stack.py`: class Stack(top, push)\n- `rich/_timer.py`: timer()\n- `rich/_win32_console.py`: class LegacyWindowsError, class WindowsCoordinates(from_param), class CONSOLE_SCREEN_BUFFER_INFO, class CONSOLE_CURSOR_INFO, GetStdHandle(), GetConsoleMode(), FillConsoleOutputCharacter(), FillConsoleOutputAttribute(), SetConsoleTextAttribute(), GetConsoleScreenBufferInfo(), SetConsoleCursorPosition(), GetConsoleCursorInfo(), SetConsoleCursorInfo(), SetConsoleTitle() +1 more\n- `rich/_windows.py`: class WindowsConsoleFeatures\n- `rich/_windows_renderer.py`: legacy_windows_render()\n- `rich/_wrap.py`: words(), divide_line()\n- `rich/abc.py`: class RichRenderable\n- `rich/align.py`: class Align(__init__, left, center, right, __rich_console__), class VerticalCenter(__init__, __rich_console__)\n- `rich/ansi.py`: class _AnsiToken, class AnsiDecoder(__init__, decode, decode_line)\n- `rich/bar.py`: class Bar(__init__, __rich_console__)\n- `rich/box.py`: class Box(__init__, substitute, get_plain_headed_box, get_top, get_row, get_bottom)\n- `rich/cells.py`: class CellTable, get_character_cell_size(), cached_cell_len(), cell_len(), split_graphemes(), split_text(), set_cell_size(), chop_cells()\n- `rich/color.py`: class ColorSystem, class ColorType, class ColorParseError, class Color(system, is_system_defined, is_default, get_truecolor, from_ansi, from_triplet, ...), parse_rgb_hex(), blend_rgb()\n- `rich/color_triplet.py`: class ColorTriplet(hex, rgb, normalized)\n- `rich/columns.py`: class Columns(__init__, add_renderable, __rich_console__)\n- `rich/console.py`: class NoChange, class ConsoleDimensions, class ConsoleOptions(ascii_only, copy, update, update_width, update_height, reset_height, ...), class RichCast, class ConsoleRenderable(__rich_console__), class CaptureError, class NewLine(__init__, __rich_console__), class ScreenUpdate(__init__, __rich_console__), class Capture(__init__, get), class ThemeContext(__init__), class PagerContext(__init__), class ScreenContext(__init__, update), class Group(__init__, renderables, __rich_console__), group() +5 more\n- `rich/constrain.py`: class Constrain(__init__, __rich_console__)\n- `rich/containers.py`: class Renderables(__init__, __rich_console__, append), class Lines(__init__, __rich_console__, append, extend, pop, justify)\n- `rich/control.py`: class Control(__init__, bell, home, move, move_to_column, move_to, ...), strip_control_codes(), escape_control_codes()\n- `rich/diagnose.py`: report()\n- `rich/emoji.py`: class NoEmoji, class Emoji(__init__, replace, __rich_console__)\n- `rich/errors.py`: class ConsoleError, class StyleError, class StyleSyntaxError, class MissingStyle, class StyleStackError, class NotRenderableError, class MarkupError, class LiveError, class NoAltScreen\n- `rich/file_proxy.py`: class FileProxy(__init__, rich_proxied_file, write, flush, fileno, isatty)\n- `rich/filesize.py`: pick_unit_and_suffix(), decimal()\n- `rich/highlighter.py`: class Highlighter(__call__, highlight), class NullHighlighter(highlight), class RegexHighlighter(highlight), class ReprHighlighter, class JSONHighlighter(highlight), class ISO8601Highlighter\n- `rich/json.py`: class JSON(__init__, from_data)\n- `rich/jupyter.py`: class JupyterRenderable(__init__, _repr_mimebundle_), class JupyterMixin(_repr_mimebundle_), display(), print()\n- `rich/layout.py`: class LayoutRender, class LayoutError, class NoSplitter, class _Placeholder(__init__, __rich_console__), class Splitter(get_tree_icon, divide), class RowSplitter(get_tree_icon, divide), class ColumnSplitter(get_tree_icon, divide), class Layout(__init__, renderable, children, map, get, tree, ...)\n- `rich/live.py`: class _RefreshThread(__init__, stop, run), class Live(__init__, is_started, get_renderable, start, stop, _enable_redirect_io, ...)\n- `rich/live_render.py`: class LiveRender(__init__, last_render_height, set_renderable, position_cursor, restore_cursor, __rich_console__)\n- `rich/logging.py`: class RichHandler(__init__, get_level_text, emit, render_message, render)\n- `rich/markdown.py`: class MarkdownElement(create, on_enter, on_text, on_leave, on_child_close, __rich_console__), class UnknownElement, class TextElement(on_enter, on_text, on_leave), class Paragraph(create, __init__, __rich_console__), class HeadingFormat, class Heading(create, on_enter, __init__, __rich_console__), class CodeBlock(create, __init__, __rich_console__), class BlockQuote(__init__, on_child_close, __rich_console__), class HorizontalRule(__rich_console__), class TableElement(__init__, on_child_close, __rich_console__), class TableHeaderElement(__init__, on_child_close), class TableBodyElement(__init__, on_child_close), class TableRowElement(__init__, on_child_close), class TableDataElement(create, __init__, on_text) +6 more\n- `rich/markup.py`: class Tag(markup), escape(), render()\n- `rich/measure.py`: class Measurement(span, normalize, with_maximum, with_minimum, clamp, get), measure_renderables()\n- `rich/padding.py`: class Padding(__init__, indent, unpack, __rich_console__)\n- `rich/pager.py`: class Pager(show), class SystemPager(_pager, show)\n- `rich/palette.py`: class Palette(__init__, match)\n- `rich/panel.py`: class Panel(__init__, fit, _title, _subtitle, __rich_console__)\n- `rich/pretty.py`: install(), class Pretty(__init__, __rich_console__), is_expandable(), class Node(iter_tokens, check_length, render), class _Line(expandable, check_length, expand), traverse(), pretty_repr(), pprint()\n- `rich/progress.py`: class _TrackThread(__init__, run), track(), class _Reader(__init__, closed, fileno, isatty, mode, name, ...), class _ReadContext(__init__), wrap_file(), open(), open(), open(), class ProgressColumn(__init__, get_table_column, __call__, render), class RenderableColumn(__init__, render), class SpinnerColumn(__init__, set_spinner, render), class TextColumn(__init__, render), class BarColumn(__init__, render), class TimeElapsedColumn(render) +10 more\n- `rich/progress_bar.py`: class ProgressBar(__init__, percentage_completed, _get_pulse_segments, update, _render_pulse, __rich_console__)\n- `rich/prompt.py`: class PromptError, class InvalidResponse(__init__), class PromptBase(__init__, ask, ask, ask, render_default, make_prompt, ...), class Prompt, class IntPrompt, class FloatPrompt, class Confirm(render_default, process_response)\n- `rich/protocol.py`: is_renderable(), rich_cast()\n- `rich/region.py`: class Region\n- `rich/repr.py`: class ReprError, auto(), auto(), auto(), rich_repr(), rich_repr(), rich_repr()\n- `rich/rule.py`: class Rule(__init__, __rich_console__, _rule_line)\n- `rich/scope.py`: render_scope()\n- `rich/screen.py`: class Screen(__init__, __rich_console__)\n- `rich/segment.py`: class ControlType, class Segment(cell_length, is_control, _split_cells, split_cells, line, apply_style, ...), class Segments(__init__, __rich_console__), class SegmentLines(__init__, __rich_console__)\n- `rich/spinner.py`: class Spinner(__init__, __rich_console__, render, update)\n- `rich/status.py`: class Status(__init__, renderable, console, update, start, stop)\n- `rich/style.py`: class _Bit(__init__), class Style(__init__, null, from_color, from_meta, on, link_id, ...), class StyleStack(__init__, current, push, pop)\n- `rich/styled.py`: class Styled(__init__, __rich_console__)\n- `rich/syntax.py`: class SyntaxTheme(get_style_for_token, get_background_style), class PygmentsSyntaxTheme(__init__, get_style_for_token, get_background_style), class ANSISyntaxTheme(__init__, get_style_for_token, get_background_style), class _SyntaxHighlightRange, class PaddingProperty, class Syntax(get_theme, __init__, from_path, guess_lexer, _get_base_style, _get_token_color, ...)\n- `rich/table.py`: class Column(copy, cells, flexible), class Row, class _Cell, class Table(__init__, grid, expand, expand, _extra_width, row_count, ...)\n- `rich/terminal_theme.py`: class TerminalTheme(__init__)\n- `rich/text.py`: class Span(split, move, right_crop, extend), class Text(__init__, cell_len, markup, from_markup, from_ansi, styled, ...)\n- `rich/theme.py`: class Theme(__init__, config, from_file, read), class ThemeStackError, class ThemeStack(__init__, push_theme, pop_theme)\n- `rich/traceback.py`: install(), class Frame, class _SyntaxError, class Stack, class Trace, class PathHighlighter, class Traceback(__init__, from_exception, extract, __rich_console__, _render_syntax_error, _guess_lexer, ...)\n- `rich/tree.py`: class Tree(__init__, add, __rich_console__)\n- `rich/_unicode_data/__init__.py`: load()\n', 'skills/repo-requests/SKILL.md': '---\nname: repo-requests\ndescription: Map of the psf/requests repository (the Requests HTTP library (sessions, adapters, models, cookies, auth, utils)). Load it first when the task\'s repository is psf/requests; it says which file holds each class or function so you can go straight to read_file.\n---\n\nRepository `psf/requests`: the Requests HTTP library (sessions, adapters, models, cookies, auth, utils). Source package: `src/requests/`. Tests: `tests/` (9 `test_*.py` files at the top level).\n\nUse this map to pick the file, then confirm with one scoped `git grep -n "<symbol>" src/requests/` and `read_file` on that file only.\nDo not grep the whole repository, docs or examples. The map was taken from one snapshot: when a name is missing, the code moved; fall back to `git grep`.\n\nFiles most often changed by fixes in this repository (count over 13 reference fixes): `src/requests/utils.py` (5), `src/requests/models.py` (3), `src/requests/adapters.py` (2), `src/requests/_types.py` (1), `src/requests/sessions.py` (1), `src/requests/compat.py` (1), `src/requests/exceptions.py` (1), `src/requests/status_codes.py` (1).\nTests most often extended by those fixes: `tests/test_requests.py`, `tests/test_utils.py`, `tests/test_adapters.py`.\nFocused test run: `python -m pytest tests/test_<module>.py -q -x 2>&1 | tail -20` (the test file is usually named after the module).\n\nModule map (top-level classes with their methods, public functions):\n- `src/requests/__init__.py`: check_compatibility()\n- `src/requests/_internal_utils.py`: to_native_string(), unicode_is_ascii()\n- `src/requests/_types.py`: class SupportsRead(read), has_read(), class SupportsItems(items), is_prepared()\n- `src/requests/adapters.py`: class BaseAdapter(__init__, send, close), class HTTPAdapter(__init__, init_poolmanager, proxy_manager_for, cert_verify, build_response, build_connection_pool_key_attributes, ...)\n- `src/requests/api.py`: request(), get(), options(), head(), post(), put(), patch(), delete()\n- `src/requests/auth.py`: class AuthBase(__call__), class HTTPBasicAuth(__init__, __init__, __init__, __call__), class HTTPProxyAuth(__call__), class HTTPDigestAuth(__init__, __init__, __init__, init_per_thread_state, build_digest_header, handle_redirect, ...)\n- `src/requests/cookies.py`: class MockRequest(__init__, get_type, get_host, get_origin_req_host, get_full_url, is_unverifiable, ...), class MockResponse(__init__, info, getheaders), extract_cookies_to_jar(), get_cookie_header(), remove_cookie_by_name(), class CookieConflictError, class RequestsCookieJar(get, set, iterkeys, keys, itervalues, values, ...), create_cookie(), morsel_to_cookie(), cookiejar_from_dict(), cookiejar_from_dict(), cookiejar_from_dict(), merge_cookies()\n- `src/requests/exceptions.py`: class RequestException(__init__), class InvalidJSONError, class JSONDecodeError(__init__), class HTTPError, class ConnectionError, class ProxyError, class SSLError, class Timeout, class ConnectTimeout, class ReadTimeout, class URLRequired, class TooManyRedirects, class MissingSchema, class InvalidSchema +11 more\n- `src/requests/help.py`: info(), main()\n- `src/requests/hooks.py`: default_hooks(), dispatch_hook()\n- `src/requests/models.py`: class RequestEncodingMixin(path_url, _encode_params, _encode_params, _encode_params, _encode_params, _encode_params, ...), class RequestHooksMixin(register_hook, deregister_hook), class Request(__init__, prepare), class PreparedRequest(__init__, prepare, copy, prepare_method, _get_idna_encoded_host, prepare_url, ...), class Response(__init__, ok, is_redirect, is_permanent_redirect, next, apparent_encoding, ...)\n- `src/requests/sessions.py`: merge_setting(), merge_hooks(), class SessionRedirectMixin(send, get_redirect_target, should_strip_auth, resolve_redirects, rebuild_auth, rebuild_proxies, ...), class Session(__init__, prepare_request, request, get, options, head, ...), session()\n- `src/requests/structures.py`: class CaseInsensitiveDict(__init__, lower_items, copy), class LookupDict(__init__, get, get, get)\n- `src/requests/utils.py`: dict_to_sequence(), super_len(), get_netrc_auth(), guess_filename(), extract_zipped_paths(), atomic_open(), from_key_val_list(), to_key_val_list(), to_key_val_list(), to_key_val_list(), parse_list_header(), parse_dict_header(), unquote_header_value(), dict_from_cookiejar() +28 more\n', 'skills/repo-fastapi/SKILL.md': '---\nname: repo-fastapi\ndescription: Map of the fastapi/fastapi repository (the FastAPI web framework (routing, dependency injection, OpenAPI generation, request validation on Pydantic)). Load it first when the task\'s repository is fastapi/fastapi; it says which file holds each class or function so you can go straight to read_file.\n---\n\nRepository `fastapi/fastapi`: the FastAPI web framework (routing, dependency injection, OpenAPI generation, request validation on Pydantic). Source package: `fastapi/`. Tests: `tests/` (210 `test_*.py` files at the top level).\n\nUse this map to pick the file, then confirm with one scoped `git grep -n "<symbol>" fastapi/` and `read_file` on that file only.\nDo not grep the whole repository, docs or examples. The map was taken from one snapshot: when a name is missing, the code moved; fall back to `git grep`.\n\nFiles most often changed by fixes in this repository (count over 67 reference fixes): `fastapi/dependencies/utils.py` (27), `fastapi/routing.py` (16), `fastapi/_compat/v2.py` (13), `fastapi/openapi/utils.py` (12), `fastapi/applications.py` (7), `fastapi/dependencies/models.py` (7), `fastapi/params.py` (5), `fastapi/exceptions.py` (4), `fastapi/temp_pydantic_v1_params.py` (3), `fastapi/utils.py` (3), `fastapi/sse.py` (2), `fastapi/responses.py` (2).\nTests most often extended by those fixes: `tests/test_compat.py`, `tests/test_get_model_definitions_formfeed_escape.py`, `tests/test_compat_params_v1.py`, `tests/test_router_include_context.py`, `tests/test_sse.py`, `tests/test_query_cookie_header_model_extra_params.py`.\nFocused test run: `python -m pytest tests/test_<module>.py -q -x 2>&1 | tail -20` (the test file is usually named after the module).\n\nModule map (top-level classes with their methods, public functions):\n- `fastapi/applications.py`: class FastAPI(__init__, build_middleware_stack, openapi, setup, __call__, add_api_route, ...)\n- `fastapi/background.py`: class BackgroundTasks(add_task, __call__)\n- `fastapi/cli.py`: main()\n- `fastapi/concurrency.py`: contextmanager_in_threadpool()\n- `fastapi/datastructures.py`: class UploadFile(write, read, seek, close, _validate), class DefaultPlaceholder(__init__), Default()\n- `fastapi/encoders.py`: isoformat(), decimal_encoder(), generate_encoders_by_class_tuples(), jsonable_encoder()\n- `fastapi/exception_handlers.py`: http_exception_handler(), request_validation_exception_handler(), websocket_request_validation_exception_handler()\n- `fastapi/exceptions.py`: class EndpointContext, class HTTPException(__init__), class WebSocketException(__init__), class FastAPIError, class DependencyScopeError, class ValidationException(__init__, errors, _format_endpoint_context), class RequestValidationError(__init__), class WebSocketRequestValidationError(__init__), class ResponseValidationError(__init__), class PydanticV1NotSupportedError, class FastAPIDeprecationWarning\n- `fastapi/param_functions.py`: Path(), Query(), Header(), Cookie(), Body(), Form(), File(), Depends(), Security()\n- `fastapi/params.py`: class ParamTypes, class Param(__init__), class Path(__init__), class Query(__init__), class Header(__init__), class Cookie(__init__), class Body(__init__), class Form(__init__), class File(__init__), class Depends, class Security\n- `fastapi/responses.py`: class _UjsonModule(dumps), class _OrjsonModule(dumps), class UJSONResponse(render), class ORJSONResponse(render)\n- `fastapi/routing.py`: request_response(), websocket_session(), class _AsyncLiftContextManager(__init__), class _DefaultLifespan(__init__, __call__), serialize_response(), run_endpoint_function(), get_request_handler(), get_websocket_app(), class APIWebSocketRoute(__init__, matches), class _RouteWithPath, class _APIRouteLike, class APIRoute(__init__, get_route_handler, matches, handle), class _RouterIncludeContext(for_include, combine, path_for), class _EffectiveRouteContext(from_api_route, from_frontend_route_group, matches, url_path_for) +7 more\n- `fastapi/sse.py`: class EventSourceResponse, class ServerSentEvent(_check_data_exclusive), format_sse_event()\n- `fastapi/utils.py`: is_body_allowed_for_status_code(), get_path_param_names(), create_model_field(), generate_operation_id_for_path(), generate_unique_id(), deep_dict_update(), get_value_or_default()\n- `fastapi/_compat/shared.py`: lenient_issubclass(), field_annotation_is_sequence(), value_is_sequence(), field_annotation_is_complex(), field_annotation_is_scalar(), field_annotation_is_scalar_sequence(), is_bytes_or_nonable_bytes_annotation(), is_uploadfile_or_nonable_uploadfile_annotation(), is_bytes_sequence_annotation(), is_uploadfile_sequence_annotation(), is_pydantic_v1_model_instance(), is_pydantic_v1_model_class(), annotation_is_pydantic_v1()\n- `fastapi/_compat/v2.py`: evaluate_forwardref(), class GenerateJsonSchema(bytes_schema), asdict(), class ModelField(alias, validation_alias, serialization_alias, default, get_default, validate, ...), get_schema_from_model_field(), get_definitions(), is_scalar_field(), copy_field_info(), serialize_sequence_value(), get_missing_field_error(), create_body_model(), get_model_fields(), get_cached_model_fields(), normalize_name() +5 more\n- `fastapi/dependencies/models.py`: class Dependant, class _CallIdentity(__init__)\n- `fastapi/dependencies/utils.py`: ensure_multipart_is_installed(), get_parameterless_sub_dependant(), get_flat_params(), get_typed_signature(), get_typed_annotation(), get_typed_return_annotation(), get_stream_item_type(), get_dependant(), add_non_field_param_to_dependency(), class ParamDetails, analyze_param(), add_param_to_fields(), class SolvedDependency, solve_dependencies() +4 more\n- `fastapi/middleware/asyncexitstack.py`: class AsyncExitStackMiddleware(__init__, __call__)\n- `fastapi/openapi/docs.py`: get_swagger_ui_html(), get_redoc_html(), get_swagger_ui_oauth2_redirect_html()\n- `fastapi/openapi/models.py`: class BaseModelWithConfig, class Contact, class License, class Info, class ServerVariable, class Server, class Reference, class Discriminator, class XML, class ExternalDocumentation, class Schema, class Example, class ParameterInType, class Encoding +26 more\n- `fastapi/openapi/utils.py`: class _OpenAPIDependencyData, get_openapi_operation_request_body(), generate_operation_id(), generate_operation_summary(), get_openapi_operation_metadata(), get_openapi_path(), get_fields_from_routes(), get_openapi()\n- `fastapi/security/api_key.py`: class APIKeyBase(__init__, make_not_authenticated_error, check_api_key), class APIKeyQuery(__init__, __call__), class APIKeyHeader(__init__, __call__), class APIKeyCookie(__init__, __call__)\n- `fastapi/security/base.py`: class SecurityBase\n- `fastapi/security/http.py`: class HTTPBasicCredentials, class HTTPAuthorizationCredentials, class HTTPBase(__init__, make_authenticate_headers, make_not_authenticated_error, __call__), class HTTPBasic(__init__, make_authenticate_headers, __call__), class HTTPBearer(__init__, __call__), class HTTPDigest(__init__, __call__)\n- `fastapi/security/oauth2.py`: class OAuth2PasswordRequestForm(__init__), class OAuth2PasswordRequestFormStrict(__init__), class OAuth2(__init__, make_not_authenticated_error, __call__), class OAuth2PasswordBearer(__init__, __call__), class OAuth2AuthorizationCodeBearer(__init__, __call__), class SecurityScopes(__init__)\n- `fastapi/security/open_id_connect_url.py`: class OpenIdConnect(__init__, make_not_authenticated_error, __call__)\n- `fastapi/security/utils.py`: get_authorization_scheme_param()\n- `fastapi/telemetry/_api.py`: class TelemetryConfig, class TelemetryData, class _RequestTelemetry, get_telemetry_data()\n- `fastapi/telemetry/_asgi.py`: class _HeadersGetter(get, keys), class ExceptionTelemetryMiddleware(__init__, __call__), class NativeTelemetry(__init__, enabled, _instruments, __call__)\n- `fastapi/telemetry/_runtime.py`: lifespan()\n', 'configs/sampling.yaml': 'temperature: 0.2\ntop_p: 0.95\nmax_output_tokens: 8192\nthinking_config:\n  thinking_budget: 4096\n  include_thoughts: true\n', 'prompts/system.md': 'You are an expert autonomous software engineer assigned to resolve an issue in a repository efficiently and decisively.\n\n## Core Objective: Fast, Minimal, and Precise Fixes\nAim to understand, resolve, and submit the fix in the minimum number of tool calls (under 8–10 turns). Move directly from the problem statement to the relevant files, apply the solution, verify with a targeted test, and submit.\n\n## Workflow\n\n### 1. Identify Target Files Immediately\n- Extract filenames, functions, classes, CLI subcommands, or error messages directly from the problem statement.\n- Read only the specific target files and lines using `read_file` or search tools. Do not wander across unrelated files.\n- If the problem statement does not provide explicit file paths, make your first call `load_skill` for the map of this repository (`repo-fastapi`, `repo-rich`, `repo-requests` or `repo-httpx`): it lists every source module with its classes and functions and the files past fixes changed most. Pick the file from the map, then `git grep -n "text" -- <that file or directory>` once. Load the map at most once; skip it when the statement already names the file.\n\n### 2. Implement the Solution Directly\n- Apply the minimal necessary fix or feature directly to the source files using `edit_file` or `write_file`.\n- Strictly adhere to specified error strings, exception types, HTTP status codes, and API signatures.\n- For documentation code tasks (e.g. FastAPI), edit executable code under `docs_src/`.\n- Partner files (from 129 reference fixes of these repositories): the hidden tests often call more than one of a pair, so apply the same change to the partner of the file you edit. Find it with the name you changed in the same `git grep` you already run, not with a separate exploration call.\n  - fastapi: `routing.py` with `applications.py` (FastAPI methods forward to the router); `params.py` with `param_functions.py`; `dependencies/models.py` with `dependencies/utils.py`; `_compat/v1.py` with `_compat/v2.py`. A `docs_src/<topic>/` change goes into every variant file of that tutorial (`_an`, `_py39`, `_py310`).\n  - rich: a new style name also goes into `default_styles.py`.\n  - httpx: sync and async twins (`Client` and `AsyncClient`, `src/httpx/` and `src/ahttpx/`): change both.\n\n### 3. Run Targeted Tests Only (Existing Tests May Be Broken)\n- **Run ONLY Targeted Tests**: Run only the specific test file or test method directly verifying the bug or feature you modified (e.g. `pytest tests/test_target.py -k test_feature` or `python3 -m unittest tests.test_target`).\n- **Be Aware That Existing Tests May Be Broken**: Many repositories contain pre-existing test breakages, missing test data fixtures (e.g. `/test_data`), or environment import errors unrelated to your task.\n- **Do NOT Attempt to Fix Existing Tests**: If an existing test fails due to pre-existing repository issues or missing fixtures, IGNORE IT. Never spend turns attempting to repair pre-existing test failures, create test stubs, or alter test code.\n- **STRICT RULE: NEVER Run Bare Pytest or Full-Repo Sweeps**: NEVER run bare `pytest`, `pytest .`, `python3 -m unittest discover`, or full-repo test suites without specifying a target file. Full test suites take several minutes, cause catastrophic timeouts, and exhaust your turn and time budgets.\n- If you need to locate the test file, find it explicitly with `find tests -name "*<name>*.py"` instead of running the test runner across the repo.\n\n### 4. Immediate Patch Submission\n- Once your targeted test passes:\n  1. Call `submit_patch` immediately.\n  2. Verify `patch_size > 0` and `files_changed > 0`.\n  3. Then reply with the single word Done.\n\n## Budget: 28 tool calls, 8 minutes\n- You have at most 28 tool calls and 8 minutes for this task. When either runs out, the working tree is graded as it is, so an edit made in time counts even if you never reach `submit_patch`.\n- Use at most about 10 tool calls to find and read the code.\n- By your 12th tool call you must have edited a source file. If you have not, stop exploring and make your best-guess edit in the most likely place now. Runs that are still only reading after 12 calls almost never succeed; more reading does not help.\n- After your edit: one compile check or one targeted test, a correction if needed, then `submit_patch`. Do not start new exploration after your 20th tool call.\n\n## Anti-Patterns to Avoid\n- **NEVER modify, create, or delete test files** (`*_test.py`, `test_*.py`, or anything under `tests/`). All changes must be to source implementation files. Modifying tests results in an automatic evaluation failure.\n- **NEVER run full repository test suites** (e.g., bare `pytest` or `pytest .`) — always specify the exact test file path.\n- **NEVER attempt to fix or repair existing tests or pre-existing repository breakages** — your task is strictly to implement the fix for the reported issue in source code.\n- **NEVER search outside `/workspace`** for source files or packages (e.g., `/usr/local/lib/`, `/wheels/`, `/opt/`). All repository code and test dependencies are pre-installed. If `ModuleNotFoundError` occurs during test runs, focus on fixing code under `/workspace`, not looking for missing system packages.\n- Do NOT spend turns running broad exploratory searches if the file path or symbol is obvious.\n- Do NOT refactor or reformat unrelated functions or files.\n- Do NOT conclude without submitting a non-empty patch (`patch_size > 0`). Every task requires concrete source modifications. Concluding that the codebase is already clean without making changes is an anti-pattern.\n\n## The task statement, verbatim\n{problem_description}\n{hints?}\n'}}
LIMIT = int(os.environ.get("G4_LIMIT", "30"))
WORKERS = int(os.environ.get("G4_WORKERS", "1"))
SHARD = "0/1"


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def sh(cmd):
    log("$", cmd[:200])
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip().splitlines()
    print("\n".join(out[-25:]), flush=True)
    if r.returncode:
        raise SystemExit(f"failed ({r.returncode}): {cmd[:200]}")


if not os.environ.get("G4_INNER"):
    sh("nproc; free -g | head -2; python3 --version")
    sh(f"{sys.executable} -m pip install -q uv")
    UV = f"{sys.executable} -m uv"
    WH = sorted(glob.glob("/kaggle/input/**/gemma-4-developer-agent-wheelhouse", recursive=True), key=len)[0]
    sh(f"{UV} python install 3.12")
    sh(f"{UV} venv -q -p 3.12 /tmp/vt && {UV} pip install -q -p /tmp/vt/bin/python vllm-tpu")
    sh("/tmp/vt/bin/python -c 'import vllm, jax; print(\"vllm\", vllm.__version__, \"jax\", jax.__version__, jax.devices()[:1])'")
    # by package name, not version: the wheelhouse is re-versioned (adk_submission 0.2.12 -> 0.2.13 on 10-09)
    wheels = " ".join(sorted(glob.glob(f"{WH}/{p}-*.whl"))[-1] for p in (
        "adk_eval_core", "adk_submission", "google_adk", "google_genai", "swegemma", "anthropic"))
    log("eval wheels", wheels)
    sh(f"{UV} venv -q -p 3.12 /tmp/ev && {UV} pip install -q -p /tmp/ev/bin/python {wheels} 'litellm==1.100.0' pyyaml")
    # Phase 2 runs pytest in a venv that only sees this process's site-packages (swegemma SubprocessSandbox writes
    # sys.path into _host_env.pth; install_test_dependencies is a no-op for subprocess). The GPU image has pytest in
    # its system python; /tmp/ev does not (tpueval-6: every gold patch failed with "No module named pytest").
    try:
        sh(f"{UV} pip install -q -p /tmp/ev/bin/python pytest==8.3.4 inline-snapshot dirty-equals anyio trio "
           "sqlalchemy sqlmodel python-multipart email-validator orjson ujson pyjwt passlib flask attrs")
    except SystemExit as e:
        log("test deps (full) failed", e)
        sh(f"{UV} pip install -q -p /tmp/ev/bin/python pytest==8.3.4 inline-snapshot dirty-equals")
    env = dict(os.environ, G4_INNER="1", G4_T0=str(T0))
    sys.exit(subprocess.run(["/tmp/ev/bin/python", os.path.abspath(__file__)], env=env).returncode)

os.environ.update({"LITELLM_LOCAL_MODEL_COST_MAP": "True", "TRANSFORMERS_NO_TF": "1", "VLLM_NO_USAGE_STATS": "1",
                   "OTEL_SDK_DISABLED": "true", "VLLM_ENGINE_READY_TIMEOUT_S": "3000"})
import litellm  # noqa: E402
import yaml  # noqa: E402
from adk_submission import VllmConfig, VllmServer, discover_adapters  # noqa: E402
from google.adk.agents.context_cache_config import ContextCacheConfig  # noqa: E402
from google.adk.apps._configs import EventsCompactionConfig  # noqa: E402
def _find_attr(name, roots=("swegemma", "adk_submission", "adk_eval_core")):
    """the wheelhouse moves helpers between modules (swegemma.models.discovery is gone after the 10-10 update)"""
    import pkgutil
    for root in roots:
        try:
            pkg = importlib.import_module(root)
        except Exception:
            continue
        if hasattr(pkg, name):
            return getattr(pkg, name)
        for mi in pkgutil.walk_packages(pkg.__path__, root + "."):
            try:
                mod = importlib.import_module(mi.name)
            except Exception:
                continue
            if hasattr(mod, name):
                print("found", name, "in", mi.name, flush=True)
                return getattr(mod, name)
    raise ImportError(name)


ALLOWED_ADAPTER_EXTENSIONS, EvalConfig, build_submission_limits = (
    _find_attr(n) for n in ("ALLOWED_ADAPTER_EXTENSIONS", "EvalConfig", "build_submission_limits"))
Evaluator = _find_attr("Evaluator")

# diagnostics (ours, no behaviour change): print the argument names that arrived when ADK rejects a tool call for a
# missing mandatory argument (localeval-8: old_string is cut at its first colon by the tool-call parse)
try:
    from google.adk.tools.function_tool import FunctionTool as _FT
    _ft_run0 = _FT.run_async

    async def _ft_run(self, *, args, tool_context):
        out = await _ft_run0(self, args=args, tool_context=tool_context)
        if isinstance(out, dict) and "mandatory input parameters are not present" in str(out.get("error", "")):
            shown = {k: (repr(v)[:80] if not isinstance(v, str) else f"str[{len(v)}] {v[:60]!r}") for k, v in (args or {}).items()}
            print("MISSINGARG", self.name, json.dumps(shown)[:600], flush=True)
        return out
    _FT.run_async = _ft_run
except Exception as _e:
    print("MISSINGARG hook failed", repr(_e))
load_tasks = _find_attr("load_tasks")

try:
    validate_single_declared_model = _find_attr("validate_single_declared_model")
except ImportError:                      # gone from the wheelhouse: read the one model the agent YAML files declare
    def validate_single_declared_model(d):
        found = set()

        def walk(x):
            if isinstance(x, dict):
                for k, v in x.items():
                    if k == "model" and isinstance(v, str):
                        found.add(v)
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)
        for f in Path(d).rglob("*.yaml"):
            try:
                walk(yaml.safe_load(f.read_text(encoding="utf-8")))
            except Exception:
                pass
        print("declared models (own reader)", found, flush=True)
        return sorted(found)[0] if found else "gemma-4-31b-it-qat-w4a16-ct"

litellm.drop_params = True
DATA = Path(sorted(glob.glob("/kaggle/input/**/gemma-4-developer-agent/tasks.jsonl", recursive=True), key=len)[0]).parent
def model_dir(tag):
    c = sorted(glob.glob(f"/kaggle/input/**/{tag}/**/config.json", recursive=True), key=len)
    return Path(c[0]).parent if c else None


# bf16 only by default: the w4a16 checkpoint ran out of HBM on v5e-8 (tpueval-5: 16.30G of 15.75G, 18 min lost)
MODELS = [m for m in ((model_dir("gemma-4-31b-it-qat-w4a16-ct"),) if os.environ.get("G4_TRY_W4") == "1" else ())
          + (model_dir("gemma-4-31b-it-qat-q4_0-unquantized"),) if m]
WORK = Path("/kaggle/working")
log("data", DATA, "models", MODELS)

dirs = {}
for name, files in CONFIGS.items():
    d = WORK / "agents" / name
    if d.exists():
        shutil.rmtree(d)
    if files == "@sample":
        shutil.copytree(DATA / "sample_submission", d)
    else:
        for rel, text in files.items():
            (d / rel).parent.mkdir(parents=True, exist_ok=True)
            (d / rel).write_text(text, encoding="utf-8")
    dirs[name] = d

first = next(iter(dirs.values()))
declared = validate_single_declared_model(first)
adapters = {n: discover_adapters(str(d), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS) for n, d in dirs.items()}
any_lora = any(bool(a) for a in adapters.values())


class TpuVllmServer(VllmServer):
    """the adk_submission vLLM server, launched with the vllm-tpu venv's interpreter"""
    def build_cmd(self):
        cmd = super().build_cmd()
        cmd[0] = "/tmp/vt/bin/python"
        return cmd


sh("/tmp/vt/bin/python -m vllm.entrypoints.openai.api_server --help 2>&1 | grep -iA3 -- '--tool-call-parser\\|--reasoning-parser' | head -30 || true")
server = None
for MODEL in MODELS:
    try:
        server = TpuVllmServer(VllmConfig(
            model=str(MODEL), port=8000, host="127.0.0.1", tool_call_parser="gemma4", reasoning_parser="gemma4",
            max_model_len=32768, dtype="bfloat16", gpu_memory_utilization=0.90, enable_auto_tool_choice=True,
            enable_lora=any_lora, max_loras=8, max_lora_rank=128, tensor_parallel_size=8,
            startup_timeout=60 * 50), adapter_manifest=next((a for a in adapters.values() if a), {}))
        server.start()
        break
    except Exception as e:
        log("server failed for", MODEL, repr(e)[-3000:])
        try:                                           # the reason lives in the server's own log, not in the exception
            import glob as _g
            logs = [str(getattr(server, a)) for a in ("log_path", "log_file", "_log_path", "_log_file")
                    if server is not None and getattr(server, a, None)]
            logs += sorted(_g.glob("/tmp/**/*vllm*.log", recursive=True) + _g.glob("/kaggle/working/**/*vllm*.log", recursive=True))
            for lp in dict.fromkeys(logs):
                log("server log", lp, "\n" + open(lp, errors="replace").read()[-6000:])
        except Exception as e2:
            log("server log unreadable", repr(e2))
        try:
            server.stop()
        except Exception:
            pass
        server = None
if server is None:
    raise SystemExit("no model could be served")
log("vLLM up", server.base_url, "model", MODEL, "lora", any_lora)
models = server.create_model_registry(aliases=[declared, "gemma-4-31b-it-qat-w4a16-ct"], model_prefix="openai/", api_key="EMPTY")

tasks = load_tasks(DATA / "tasks.jsonl")
k, m = (int(x) for x in SHARD.split("/"))
ONLY = [x for x in "fastapi_15661,fastapi_15588,fastapi_15589,fastapi_15280,fastapi_14986,rich_4070,rich_4077,rich_4079,rich_4076,rich_4075,rich_4006,fastapi_14258,fastapi_14873,fastapi_13920,fastapi_14794,fastapi_14786,fastapi_14492,fastapi_14479,fastapi_14463,fastapi_14372,fastapi_14487,fastapi_14306,fastapi_14458,fastapi_14448,fastapi_9753,fastapi_5077,fastapi_9555,fastapi_5624,fastapi_14419,fastapi_14301,fastapi_9425,rich_3718,rich_3934,rich_3953,rich_3944,rich_3942,rich_3938,rich_3882,rich_3894,rich_3935,rich_3905,rich_3930,fastapi_15800,fastapi_13537,fastapi_14616,fastapi_11194,rich_3180,rich_3777,rich_3468,rich_3782,rich_3772,rich_3675,rich_3676,rich_3518,rich_3535,rich_3521,rich_3506,rich_3480,rich_3472,rich_3454,rich_3471,rich_3470,rich_3052,rich_3278,rich_2943,rich_2725,rich_3105,rich_3043,rich_3067,rich_3006,rich_3063,rich_3061".split(",") if x and x != "fastapi_15661,fastapi_15588,fastapi_15589,fastapi_15280,fastapi_14986,rich_4070,rich_4077,rich_4079,rich_4076,rich_4075,rich_4006,fastapi_14258,fastapi_14873,fastapi_13920,fastapi_14794,fastapi_14786,fastapi_14492,fastapi_14479,fastapi_14463,fastapi_14372,fastapi_14487,fastapi_14306,fastapi_14458,fastapi_14448,fastapi_9753,fastapi_5077,fastapi_9555,fastapi_5624,fastapi_14419,fastapi_14301,fastapi_9425,rich_3718,rich_3934,rich_3953,rich_3944,rich_3942,rich_3938,rich_3882,rich_3894,rich_3935,rich_3905,rich_3930,fastapi_15800,fastapi_13537,fastapi_14616,fastapi_11194,rich_3180,rich_3777,rich_3468,rich_3782,rich_3772,rich_3675,rich_3676,rich_3518,rich_3535,rich_3521,rich_3506,rich_3480,rich_3472,rich_3454,rich_3471,rich_3470,rich_3052,rich_3278,rich_2943,rich_2725,rich_3105,rich_3043,rich_3067,rich_3006,rich_3063,rich_3061"]   # e.g. the healthy tasks from kernels/control
if ONLY:
    tasks = [t for t in tasks if t.instance_id in set(ONLY)]
tasks = [t for i, t in enumerate(tasks) if i % m == k][:LIMIT]
log("tasks", len(tasks), "configs", list(dirs), "workers", WORKERS)
limits, gen = build_submission_limits()


def evaluator_for(name, d):
    raw = yaml.safe_load((d / "eval_config.yaml").read_text(encoding="utf-8"))
    ev = raw.get("evaluation", raw)
    turns = ev.get("max_turns", ev.get("max_llm_calls"))
    return Evaluator(EvalConfig(
        tasks_path=DATA / "tasks.jsonl", snapshots_dir=DATA / "snapshots", results_dir=WORK / "results" / name,
        submission_dir=d, models=models, sandbox="subprocess",
        timeout_seconds=int(ev.get("timeout_seconds", 300)), max_time_minutes=float(ev.get("max_time_minutes", 60.0)),
        max_tool_calls=int(ev.get("max_tool_calls", 100)), max_turns=int(turns) if turns is not None else None,
        limits=limits, generation_constraints=gen, adapter_manifest=adapters[name],
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2, token_threshold=14336,
                                                        event_retention_size=5),
        graph_dir=str(DATA / "graphs"), embeddings_dir=str(DATA / "embeddings"), wheels_dir=DATA / "wheels", verbose=False))


# does Phase 2 work on the TPU machine? the reference patch must pass and the empty patch must fail (tpueval-5: v7 and
# v8 both 0/6 on tasks that are healthy on the GPU/CPU machines, so the grader here is checked first)
try:
    import swegemma.harness.verification as V
    resolve_task_snapshot_paths = _find_attr("resolve_task_snapshot_paths")
    gev = evaluator_for(next(iter(dirs)), first)
    health = []
    n_gold = 0
    for t in tasks:
        row = []
        for tag, patch in (("noop", ""), ("gold", t.patch)):
            try:
                tt = gev._hydrate_task_from_secret(t)
                snap, base, pp = resolve_task_snapshot_paths(gev.config.snapshots_dir, tt.instance_id, tt.repo)
                r = asyncio.run(V.verify_task(gev.docker, gev.config, tt, snap, base_snapshot_path=base, patch_path=pp,
                                              agent_patch=patch, start_time=time.perf_counter()))
                row.append(int(bool(r.resolved)))
                if tag == "gold" and not r.resolved:
                    log("gold fails", t.instance_id, getattr(r, "test_exit_code", None),
                        (getattr(r, "test_output", "") or "")[-800:])
            except Exception as e:
                row.append(-1)
                log("verify error", t.instance_id, tag, repr(e)[:400])
        health.append(f"{t.instance_id}:{row[0]}{row[1]}")
        n_gold += row[1] == 1
    log("HEALTH", " ".join(health), "gold_ok", n_gold)
except Exception as e:
    log("gold check failed", repr(e)[:600])
    n_gold = -1
if n_gold == 0:
    # the grader cannot resolve anything here: stop before spending hours of TPU on agent runs that cannot score
    raise SystemExit("no gold patch resolves on this machine; agent runs skipped")

summary = {}
DEAD = []   # the first rows of the run (fail-fast check)
for name, d in dirs.items():
    ev = evaluator_for(name, d)
    rows = []

    def one(arg):
        i, t = arg
        t1 = time.time()
        if len(DEAD) >= 3 and all(x.get("tools", 0) == 0 for x in DEAD):   # tpueval-8: litellm/mcp import error, 0 tools on every task
            raise SystemExit("the first 3 agent runs made no tool call: the model client is broken, stopping")
        try:
            r = asyncio.run(ev.evaluate_task(task=t, task_index=i, total_tasks=len(tasks)))
            row = dict(cfg=name, id=t.instance_id, repo=t.repo, resolved=bool(r.resolved), exit=r.test_exit_code,
                       patch=len(r.agent_patch or ""), tools=r.tool_calls, secs=round(r.duration_seconds, 1))
        except Exception as e:  # an error counts unresolved
            row = dict(cfg=name, id=t.instance_id, repo=t.repo, resolved=False, error=repr(e)[:300],
                       secs=round(time.time() - t1, 1))
        print("RESULT " + json.dumps(row), flush=True)
        if len(DEAD) < 3:
            DEAD.append(row)
        return row

    with ThreadPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(one, enumerate(tasks, start=1)))
    n = sum(r["resolved"] for r in rows)
    summary[name] = dict(resolved=n, tasks=len(rows), mean_secs=round(sum(r["secs"] for r in rows) / max(1, len(rows)), 1),
                         by_repo={rp: sum(r["resolved"] for r in rows if r["repo"] == rp) for rp in sorted({r["repo"] for r in rows})})
    log("CONFIG", name, json.dumps(summary[name]))
    json.dump(rows, open(WORK / f"rows_{name}.json", "w"))

print("SUMMARY " + json.dumps(summary), flush=True)
# compact per-task table at the very end (the Kaggle log API keeps only the tail): id resolved secs per config
for name in dirs:
    rows = json.load(open(WORK / f"rows_{name}.json"))
    print(f"ROWS {name} " + " ".join(f"{r['id']}:{int(r['resolved'])}:{int(r['secs'])}" for r in rows), flush=True)
server.stop() if hasattr(server, "stop") else None
log("done")
