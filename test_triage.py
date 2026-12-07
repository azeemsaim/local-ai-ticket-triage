import io
from contextlib import redirect_stderr
from http.client import HTTPException
import json
import unittest
from unittest.mock import MagicMock, patch

from triage import ENDPOINT, ask_ollama, classify_response, main


class TriageTests(unittest.TestCase):
    def test_fixture_contract(self):
        self.assertEqual('printing', classify_response('{"category":"printing"}'))

    def test_rejects_invalid_model_outputs(self):
        for output in ('broken', '[]', '{"category":[]}', '{"category":"reboot"}',
                       '{"category":"account","command":"reset"}'):
            with self.subTest(output=output), self.assertRaises(ValueError):
                classify_response(output)

    @patch('triage.build_opener')
    def test_adapter_sends_structured_request_to_loopback(self, build_opener):
        connection = build_opener.return_value
        response = json.dumps({'message': {'content': '{"category":"account"}'}})
        connection.open.return_value = io.BytesIO(response.encode())
        self.assertEqual('account', ask_ollama('Fictional lockout', 'demo'))
        proxy, redirect = build_opener.call_args.args
        self.assertEqual({}, proxy.proxies)
        self.assertIsNone(redirect.redirect_request(None, None, 302, '', {}, 'https://example.test'))
        request = connection.open.call_args.args[0]
        self.assertEqual(ENDPOINT, request.full_url)
        self.assertEqual('account', json.loads(request.data)['format']['properties']['category']['enum'][2])
        self.assertIs(json.loads(request.data)['think'], False)

    @patch('triage.build_opener', return_value=MagicMock())
    def test_adapter_reports_truncated_reasoning_output(self, build_opener):
        body = {'message': {'content': '', 'thinking': 'long hidden reasoning'}, 'done_reason': 'length'}
        build_opener.return_value.open.return_value = io.BytesIO(json.dumps(body).encode())
        with self.assertRaisesRegex(ValueError, 'truncated'):
            ask_ollama('Fictional ticket', 'demo')

    @patch('triage.build_opener', return_value=MagicMock())
    def test_adapter_rejects_missing_response_shape(self, build_opener):
        build_opener.return_value.open.return_value = io.BytesIO(b'{}')
        with self.assertRaisesRegex(ValueError, 'Missing'):
            ask_ollama('Fictional ticket', 'demo')


    @patch('triage.ask_ollama', side_effect=HTTPException('Synthetic connection issue'))
    def test_http_parser_failure_exits_for_manual_review(self, ask_ollama):
        errors = io.StringIO()
        with (patch('sys.argv', ['triage.py', 'printer', '--model', 'demo']),
              redirect_stderr(errors), self.assertRaises(SystemExit) as raised):
            main()
        self.assertEqual(2, raised.exception.code)
        self.assertIn('Review manually', errors.getvalue())
        self.assertNotIn('Synthetic connection issue', errors.getvalue())
        ask_ollama.assert_called_once()


if __name__ == '__main__':
    unittest.main()
