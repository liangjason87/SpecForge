"""
Base class for benchmark implementations.
"""

import time
from abc import ABC, abstractmethod
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple

from sglang import set_default_backend
from sglang.test.test_utils import select_sglang_backend

from .utils import compute_metrics


class _AMLState:
    """A minimal stand-in for sglang's StreamExecutor state.

    Exposes the two operations the benchmarker uses to read results:
      - ``state[answer_key]`` -> generated text (str)
      - ``state.get_meta_info(answer_key)`` -> dict with at least
        ``completion_tokens`` (and ``prompt_tokens``)

    This lets us keep the rest of the benchmark pipeline unchanged when
    requests are sent through a remote OpenAI-compatible endpoint.
    """

    def __init__(self) -> None:
        self._answers: Dict[str, str] = {}
        self._meta: Dict[str, Dict[str, int]] = {}

    def set(
        self, key: str, text: str, prompt_tokens: int, completion_tokens: int
    ) -> None:
        self._answers[key] = text
        self._meta[key] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }

    def __getitem__(self, key: str) -> str:
        return self._answers.get(key, "")

    def get_meta_info(self, key: str) -> Dict[str, int]:
        return self._meta.get(key, {"prompt_tokens": 0, "completion_tokens": 0})


class Benchmarker(ABC):
    """
    Base class for benchmark implementations.

    Subclasses should implement:
    - load_data(): Load and preprocess dataset
    - create_sgl_function(): Create the SGL function for inference

    Optional overrides:
    - extract_answer(): Extract answer from model output (if needed)
    - compute_accuracy(): Compute accuracy metric (if applicable)
    - get_answer_keys(): Get list of answer keys for multi-turn conversations

    Args:
        num_samples: The number of samples to run the benchmark on. If not provided, all questions will be used.
        subset: The subset of the dataset to run the benchmark on. If not provided, all subsets will be used.
    """

    def __init__(
        self, num_samples: Optional[int] = None, subset: Optional[List[str]] = None
    ):
        self.num_samples = num_samples
        self.subset = subset

    @abstractmethod
    def load_data(self) -> Tuple[List[Dict[str, Any]], List[Any]]:
        """
        Load and preprocess the dataset.

        Returns:
            Tuple of (questions, labels) where:
            - questions: List of question dicts for SGL function
            - labels: List of ground truth labels (can be None if not applicable)
        """
        raise NotImplementedError

    @abstractmethod
    def create_sgl_function(self) -> Callable:
        """
        Create the SGL function for inference.

        Returns:
            SGL function decorated with @sgl.function
        """
        raise NotImplementedError

    def extract_answer(self, output: str, label: Optional[Any] = None) -> Optional[Any]:
        """
        Extract answer from model output.

        Args:
            output: Raw model output string
            label: Optional ground truth label for reference

        Returns:
            Extracted answer, or None if extraction fails
        """
        return output

    def compute_accuracy(
        self, predictions: List[Any], labels: List[Any]
    ) -> Optional[float]:
        """
        Compute accuracy metric.

        Args:
            predictions: List of predicted answers
            labels: List of ground truth labels

        Returns:
            Accuracy score (0-1), or None if not applicable
        """
        return None

    def get_answer_keys(self) -> Optional[List[str]]:
        """
        Get list of answer keys for multi-turn conversations.

        Returns:
            List of answer keys (e.g., ["answer_1", "answer_2"]), or None for single-turn
        """
        return None

    def get_max_new_tokens(self) -> int:
        """
        Get maximum number of new tokens to generate.

        Returns:
            Maximum tokens (default: 2048)
        """
        return 2048

    def run(
        self,
        host: str,
        port: int,
        batch_size: int,
        max_new_tokens: int = None,
        num_runs: int = 1,
        aml_endpoint_url: Optional[str] = None,
        aml_bearer_token: Optional[str] = None,
        aml_model_group: Optional[str] = None,
        aml_model_name: str = "model",
    ):
        """
        Run the benchmark evaluation.

        This method handles the common workflow:
        1. Initialize backend
        2. Load data
        3. Create SGL function
        4. Run inference loops
        5. Compute metrics
        6. Print results

        Args:
            host (str): The host of the SGLang server
            port (int): The port of the SGLang server
            batch_size (int): The number of prompts to process in parallel
            num_samples (int): The number of samples to run the benchmark on. If not provided, all samples will be used.
            max_new_tokens (int): Maximum number of new tokens to generate, default is 2048
            num_runs (int): The number of times to run this benchmark, default is 1. You can set it to a larger number if you want to get more stable results.
            aml_endpoint_url (str): Optional Azure ML MIR endpoint URL (OpenAI-compatible). When provided, requests
                are sent to this endpoint instead of a local SGLang server.
            aml_bearer_token (str): Optional Bearer token used to authenticate against the Azure ML endpoint.
            aml_model_group (str): Optional value for the ``azureml-model-group`` header used for traffic routing.
            aml_model_name (str): Model name to send in requests to the Azure ML endpoint. Defaults to ``"model"``.
        """
        if aml_endpoint_url:
            # Bypass sglang's backend entirely and drive the remote endpoint
            # directly with the openai SDK. We do this because sglang's
            # OpenAI chat backend either (a) rejects the few-shot prompt
            # patterns used by several benchmarks, or (b) defers them via
            # API speculative execution that never flushes when prompts
            # aren't wrapped in sgl.assistant(...).
            return self._run_aml(
                questions=None,  # lazily loaded below
                labels=None,
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
                num_runs=num_runs,
                aml_endpoint_url=aml_endpoint_url,
                aml_bearer_token=aml_bearer_token,
                aml_model_group=aml_model_group,
                aml_model_name=aml_model_name,
            )

        if not host.startswith(("http://", "https://")):
            host = f"http://{host}"
        # Initialize backend
        sglang_args = Namespace(host=host, port=port, backend="srt-no-parallel")
        set_default_backend(select_sglang_backend(sglang_args))

        # Load data
        questions, labels = self.load_data()
        if len(questions) == 0:
            print("No valid questions found. Please check the dataset format.")
            return

        # Create SGL function
        sgl_function = self.create_sgl_function()

        # Run evaluation loops
        metrics_list = []
        answer_keys = self.get_answer_keys()
        max_new_tokens = max_new_tokens or self.get_max_new_tokens()

        for _ in range(num_runs):
            tic = time.perf_counter()
            states = sgl_function.run_batch(
                questions,
                temperature=0,
                max_new_tokens=max_new_tokens,
                num_threads=batch_size,
                progress_bar=True,
            )
            latency = time.perf_counter() - tic

            # Extract predictions
            predictions = []
            primary_answer_key = answer_keys[0] if answer_keys else "answer"
            for i in range(len(states)):
                # Access answer from state object (states[i] supports dict-like access)
                output = states[i][primary_answer_key]
                if isinstance(output, str):
                    extracted = self.extract_answer(
                        output,
                        (labels[i] if labels and i < len(labels) else None),
                    )
                else:
                    extracted = output
                predictions.append(extracted)

            # Compute accuracy if applicable
            accuracy = None
            # Check if we have a labels list (even if all labels are None)
            has_labels_list = labels and len(labels) > 0

            if has_labels_list:
                # Always call compute_accuracy if we have a labels list
                # This allows it to return None, which will be displayed in print_results
                accuracy = self.compute_accuracy(predictions, labels)
                if accuracy is not None:
                    valid_count = sum(1 for p in predictions if p is not None)
                    if valid_count < len(predictions):
                        print(
                            f"Warning: {len(predictions) - valid_count} predictions could not be extracted."
                        )

            # Compute performance metrics
            metrics = compute_metrics(
                states,
                latency,
                answer_key=primary_answer_key,
                additional_answer_keys=(
                    answer_keys[1:] if answer_keys and len(answer_keys) > 1 else None
                ),
            )
            # Always set accuracy if we have a labels list (even if compute_accuracy returns None)
            # This allows print_results to show None when compute_accuracy returns None
            if has_labels_list:
                metrics.accuracy = (
                    accuracy  # Can be None if compute_accuracy returns None
                )
                if accuracy is not None:
                    metrics.num_valid_predictions = sum(
                        1 for p in predictions if p is not None
                    )

            metrics_list.append(metrics)
        return metrics_list

    # ------------------------------------------------------------------
    # Azure ML / OpenAI-compatible endpoint path
    # ------------------------------------------------------------------
    def _build_aml_messages(
        self,
        question: Dict[str, Any],
        answer_key: str,
        prior_turns: List[Dict[str, str]],
    ) -> List[Dict[str, str]]:
        """Build the chat ``messages`` payload for a single answer slot.

        Single-turn benchmarks (e.g. gsm8k, math500) provide a single
        ``"question"`` key. Multi-turn benchmarks (e.g. mtbench) provide
        ``question_1``, ``question_2``, ... in lockstep with the
        ``answer_1``, ``answer_2``, ... answer keys.

        Few-shot benchmarks (gsm8k) attach a ``few_shot_examples`` string
        to the benchmarker during ``load_data()``; we prepend it as a
        system message so the chat model gets the same context the
        original SGL completion function used.
        """
        messages: List[Dict[str, str]] = []

        few_shot = getattr(self, "few_shot_examples", None)
        if few_shot and not prior_turns:
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "You will be shown several worked examples followed by a "
                        "new question. Continue the pattern and answer the final "
                        "question.\n\n" + few_shot
                    ),
                }
            )

        # Replay prior turns (user/assistant pairs) for multi-turn benchmarks.
        messages.extend(prior_turns)

        # Figure out which question text corresponds to this answer slot.
        # Convention: ``answer_1`` <-> ``question_1`` and so on.
        # Single-turn answer key is simply ``answer`` <-> ``question``.
        if answer_key.startswith("answer_"):
            q_key = "question_" + answer_key[len("answer_") :]
        else:
            q_key = "question"

        user_text = question.get(q_key, question.get("question", ""))
        messages.append({"role": "user", "content": user_text})
        return messages

    def _run_aml(
        self,
        questions,
        labels,
        batch_size: int,
        max_new_tokens: Optional[int],
        num_runs: int,
        aml_endpoint_url: str,
        aml_bearer_token: Optional[str],
        aml_model_group: Optional[str],
        aml_model_name: str,
    ):
        try:
            import openai  # noqa: F401
            from openai import OpenAI as OpenAIClient
        except ImportError as e:
            raise RuntimeError(
                "The 'openai' package is required for --aml-endpoint-url runs. "
                "Install it with: pip install openai"
            ) from e

        # Normalize base_url. AML MIR endpoints are typically passed in as
        # the full chat-completions URL; the openai SDK appends the route
        # itself, so strip the suffix to derive the base.
        base_url = aml_endpoint_url.rstrip("/")
        for suffix in ("/chat/completions", "/completions"):
            if base_url.endswith(suffix):
                base_url = base_url[: -len(suffix)]
                break

        default_headers: Dict[str, str] = {}
        if aml_model_group:
            default_headers["azureml-model-group"] = aml_model_group

        client = OpenAIClient(
            base_url=base_url,
            api_key=aml_bearer_token or "dummy",
            default_headers=default_headers or None,
            timeout=600.0,
            max_retries=2,
        )

        # Load data here so subclass-specific state (e.g. few_shot_examples)
        # is populated before we build messages.
        questions, labels = self.load_data()
        if len(questions) == 0:
            print("No valid questions found. Please check the dataset format.")
            return

        answer_keys = self.get_answer_keys() or ["answer"]
        max_new = max_new_tokens or self.get_max_new_tokens()

        def process_one(question: Dict[str, Any]) -> _AMLState:
            state = _AMLState()
            prior_turns: List[Dict[str, str]] = []
            for ak in answer_keys:
                messages = self._build_aml_messages(question, ak, prior_turns)
                resp = client.chat.completions.create(
                    model=aml_model_name,
                    messages=messages,
                    max_tokens=max_new,
                    temperature=0,
                )
                content = resp.choices[0].message.content or ""
                usage = getattr(resp, "usage", None)
                prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
                completion_tokens = getattr(usage, "completion_tokens", 0) or 0
                state.set(ak, content, prompt_tokens, completion_tokens)
                # For multi-turn, append this turn's user msg + assistant
                # reply so the next turn carries history.
                if len(answer_keys) > 1:
                    prior_turns.extend(messages[-1:])
                    prior_turns.append({"role": "assistant", "content": content})
            return state

        metrics_list = []
        for _ in range(num_runs):
            tic = time.perf_counter()
            with ThreadPoolExecutor(max_workers=max(batch_size, 1)) as pool:
                states = list(pool.map(process_one, questions))
            latency = time.perf_counter() - tic

            predictions: List[Any] = []
            primary_answer_key = answer_keys[0]
            for i, s in enumerate(states):
                output = s[primary_answer_key]
                if isinstance(output, str):
                    extracted = self.extract_answer(
                        output,
                        (labels[i] if labels and i < len(labels) else None),
                    )
                else:
                    extracted = output
                predictions.append(extracted)

            accuracy = None
            has_labels_list = labels and len(labels) > 0
            if has_labels_list:
                accuracy = self.compute_accuracy(predictions, labels)
                if accuracy is not None:
                    valid_count = sum(1 for p in predictions if p is not None)
                    if valid_count < len(predictions):
                        print(
                            f"Warning: {len(predictions) - valid_count} predictions could not be extracted."
                        )

            metrics = compute_metrics(
                states,
                latency,
                answer_key=primary_answer_key,
                additional_answer_keys=(
                    answer_keys[1:] if len(answer_keys) > 1 else None
                ),
            )
            if has_labels_list:
                metrics.accuracy = accuracy
                if accuracy is not None:
                    metrics.num_valid_predictions = sum(
                        1 for p in predictions if p is not None
                    )

            metrics_list.append(metrics)
        return metrics_list
