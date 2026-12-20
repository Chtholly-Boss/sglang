import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from fastapi import HTTPException

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.io_struct import GenerateReqInput  # noqa: E402
from sglang.srt.managers.tokenizer_manager import TokenizerManager  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestTokenizerEncoderBatch(CustomTestCase):
    def test_each_image_waits_for_its_own_encoder_response(self):
        req = GenerateReqInput(
            input_ids=[[1, 9], [2], [3, 9]],
            image_data=[["a.png"], [None], ["b.png"]],
        )
        req.normalize_batch_and_arguments()
        # generate_request's _init_req_state constructs these before E dispatch.
        first, text, last = [req[i] for i in range(req.batch_size)]
        tm = TokenizerManager.__new__(TokenizerManager)
        tm.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["DeepseekV4ForCausalLM"])
        )
        tm.mm_processor = SimpleNamespace(
            prefer_tokenized_input=True, process_mm_data_async=AsyncMock()
        )
        first_mm = SimpleNamespace(
            input_ids=[1, 9, 9], token_type_ids=None, mm_items=[]
        )
        tm.mm_receiver = SimpleNamespace(
            recv_mm_data=AsyncMock(side_effect=[first_mm, None])
        )
        tm._validate_mm_limits = Mock()
        tm._normalize_mm_content_hashes = Mock()
        tm._validate_one_request = Mock()
        tm._create_tokenized_object = Mock()
        disagg = SimpleNamespace(
            language_only=True,
            language_model_only=False,
            enable_adaptive_dispatch_to_encoder=False,
            encoder_transfer_backend="zmq_to_tokenizer",
        )
        with patch(
            "sglang.srt.managers.tokenizer_manager.get_disagg", return_value=disagg
        ):
            tm._handle_epd_disaggregation_encode_request(req)
            asyncio.run(tm._tokenize_one_request(first))
            tm._create_tokenized_object.assert_called_with(
                first, None, first_mm.input_ids, None, first_mm, None
            )
            asyncio.run(tm._tokenize_one_request(text))
            tm._create_tokenized_object.assert_called_with(
                text, None, text.input_ids, None, None, None
            )
            with self.assertRaises(HTTPException) as exc:
                asyncio.run(tm._tokenize_one_request(last))
            self.assertEqual(exc.exception.status_code, 503)
        calls = tm.mm_receiver.recv_mm_data.await_args_list
        self.assertEqual([call.kwargs["request_obj"] for call in calls], [first, last])
        self.assertTrue(all(call.kwargs["need_wait_for_mm_inputs"] for call in calls))
        tm.mm_processor.process_mm_data_async.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
