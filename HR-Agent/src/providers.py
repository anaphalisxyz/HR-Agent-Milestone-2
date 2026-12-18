"""Model providers for live execution and deterministic testing."""

from __future__ import annotations

import hashlib
import json
import math
import re

from typing import Any, Protocol
from uuid import uuid4

from openai import OpenAI

from .contracts import ModelTurn, ModelToolCall


class ModelProvider(Protocol):

    def embed(
        self,
        texts: list[str],
    ) -> list[list[float]]: ...

    def respond(
        self,
        *,
        input_data: str | list[Any],
        instructions: str,
        tools: list[dict[str, Any]],
        safety_identifier: str,
        max_output_tokens: int,
    ) -> ModelTurn: ...


# ==========================================
# LIVE OPENAI PROVIDER
# ==========================================

class OpenAIProvider:
    """Live provider using Responses API and embeddings."""

    def __init__(
        self,
        *,
        api_key: str,
        agent_model: str,
        embedding_model: str,
        embedding_dimensions: int = 1536,
        base_url: str | None = None,
        timeout: float = 30.0,
    ) -> None:

        self.agent_model = agent_model
        self.embedding_model = embedding_model
        self.embedding_dimensions = embedding_dimensions

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=2,
        )

    def embed(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        if not texts:
            return []

        response = self.client.embeddings.create(
            model=self.embedding_model,
            input=texts,
            dimensions=self.embedding_dimensions,
        )

        ordered_items = sorted(
            response.data,
            key=lambda item: item.index,
        )

        return [
            item.embedding
            for item in ordered_items
        ]

    def respond(
        self,
        *,
        input_data: str | list[Any],
        instructions: str,
        tools: list[dict[str, Any]],
        safety_identifier: str,
        max_output_tokens: int,
    ) -> ModelTurn:

        for tool in tools:

            if (
                tool.get("type") != "function"
                or tool.get("strict") is not True
            ):
                raise ValueError(
                    "Function tools must use strict schemas."
                )

        safe_identifier = hashlib.sha256(
            safety_identifier.encode("utf-8")
        ).hexdigest()

        response = self.client.responses.create(
            model=self.agent_model,
            input=input_data,
            instructions=instructions,
            tools=tools,
            safety_identifier=safe_identifier,
            max_output_tokens=max_output_tokens,
            store=False,
            parallel_tool_calls=False,
        )

        tool_calls = []

        for item in response.output:

            if item.type == "function_call":

                arguments = json.loads(
                    item.arguments
                )

                if not isinstance(arguments, dict):
                    raise ValueError(
                        "Tool arguments must be an object."
                    )

                tool_calls.append(
                    ModelToolCall(
                        call_id=item.call_id,
                        name=item.name,
                        arguments=arguments,
                    )
                )

        usage = response.usage

        return ModelTurn(
            response_id=response.id,
            text=response.output_text or "",
            tool_calls=tool_calls,
            output_items=[
                item.model_dump(
                    mode="json",
                    exclude_none=True,
                )
                for item in response.output
            ],
            input_tokens=(
                usage.input_tokens
                if usage else 0
            ),
            output_tokens=(
                usage.output_tokens
                if usage else 0
            ),
        )


# ==========================================
# DETERMINISTIC FAKE PROVIDER
# ==========================================

class DeterministicProvider:
    """Network-free fake provider for development and tests."""

    def __init__(
        self,
        embedding_dimensions: int = 1536,
    ) -> None:

        if embedding_dimensions <= 0:
            raise ValueError(
                "Embedding dimensions must be positive."
            )

        self.embedding_dimensions = embedding_dimensions

    # ==========================================
    # EMBEDDING
    # ==========================================

    def embed(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        embeddings = []

        for text in texts:

            vector = [
                0.0
            ] * self.embedding_dimensions

            tokens = re.findall(
                r"\w+",
                text.lower(),
            )

            for token in tokens:

                digest = hashlib.sha256(
                    token.encode("utf-8")
                ).digest()

                index = int.from_bytes(
                    digest[:8],
                    byteorder="big",
                ) % self.embedding_dimensions

                vector[index] += 1.0

            norm = math.sqrt(
                sum(value ** 2 for value in vector)
            )

            if norm > 0:

                vector = [
                    value / norm
                    for value in vector
                ]

            embeddings.append(vector)

        return embeddings

    # ==========================================
    # RESPONSE HELPERS
    # ==========================================

    def _answer(
        self,
        text: str,
    ) -> ModelTurn:

        return ModelTurn(
            response_id=f"fake-{uuid4().hex}",
            text=text,
            input_tokens=0,
            output_tokens=0,
        )

    def _tool_call(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> ModelTurn:

        call_id = f"call-{uuid4().hex}"

        return ModelTurn(
            response_id=f"fake-{uuid4().hex}",
            tool_calls=[
                ModelToolCall(
                    call_id=call_id,
                    name=name,
                    arguments=arguments,
                )
            ],
            output_items=[
                {
                    "type": "function_call",
                    "call_id": call_id,
                    "name": name,
                    "arguments": json.dumps(
                        arguments,
                        ensure_ascii=False,
                    ),
                }
            ],
        )

    def _get_message(
        self,
        input_data: str | list[Any],
    ) -> str:

        if isinstance(input_data, str):
            return input_data

        for item in reversed(input_data):

            if not isinstance(item, dict):
                continue

            if item.get("role") != "user":
                continue

            content = item.get("content", "")

            if isinstance(content, str):
                return content

            if isinstance(content, list):

                return " ".join(
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict)
                )

        return ""

    # ==========================================
    # PROCESS TOOL RESULTS
    # ==========================================

    def _handle_tool_output(
        self,
        name: str,
        result: Any,
    ) -> ModelTurn:

        if isinstance(result, dict):

            if (
                result.get("error")
                or result.get("status") in {
                    "blocked",
                    "error",
                }
            ):

                return self._answer(
                    "Permintaan tidak dapat diproses "
                    "sesuai ketentuan HR."
                )

        # Policy search result

        if name == "search_hr_policy":

            chunks = result

            if isinstance(result, dict):

                chunks = result.get(
                    "chunks",
                    result.get(
                        "results",
                        result.get("citations", []),
                    ),
                )

            if not isinstance(chunks, list) or not chunks:

                return self._answer(
                    "Informasi kebijakan tidak ditemukan. "
                    "Silakan hubungi HR."
                )

            evidence = []

            for chunk in chunks:

                if not isinstance(chunk, dict):
                    continue

                document_id = chunk.get(
                    "document_id"
                )

                content = chunk.get(
                    "content",
                    chunk.get("excerpt", ""),
                )

                if document_id and content:

                    evidence.append(
                        f"{content} [{document_id}]"
                    )

            if not evidence:

                return self._answer(
                    "Bukti kebijakan belum mencukupi."
                )

            return self._answer(
                "\n".join(evidence)
            )

        # Leave balance result

        if name == "get_my_leave_balance":

            balances = result

            if isinstance(result, dict):

                balances = result.get(
                    "balances",
                    result,
                )

            if isinstance(balances, list):

                lines = []

                for balance in balances:

                    if not isinstance(balance, dict):
                        continue

                    lines.append(
                        f"{balance.get('leave_type')}: "
                        f"{balance.get('available_days')} hari"
                    )

                if lines:

                    return self._answer(
                        "Saldo cuti Anda:\n"
                        + "\n".join(lines)
                    )

            if isinstance(balances, dict):

                lines = [
                    f"{key}: {value} hari"
                    for key, value in balances.items()
                    if type(value) is int
                ]

                if lines:

                    return self._answer(
                        "Saldo cuti Anda:\n"
                        + "\n".join(lines)
                    )

            return self._answer(
                "Informasi saldo tidak tersedia."
            )

        # Leave proposal result

        if name == "prepare_leave_request":

            return self._answer(
                "Proposal cuti telah disiapkan. "
                "Silakan lakukan konfirmasi. "
                "Pengajuan tidak otomatis disetujui."
            )

        # HR ticket result

        if name == "create_hr_ticket":

            return self._answer(
                "Tiket eskalasi telah dibuat "
                "untuk ditinjau oleh HR."
            )

        return self._answer(
            "Permintaan memerlukan bantuan HR."
        )

    # ==========================================
    # MAIN RESPONSE METHOD
    # ==========================================

    def respond(
        self,
        *,
        input_data: str | list[Any],
        instructions: str,
        tools: list[dict[str, Any]],
        safety_identifier: str,
        max_output_tokens: int,
    ) -> ModelTurn:

        available_tools = {
            tool.get("name")
            for tool in tools
        }

        # Continue after tool execution

        if isinstance(input_data, list):

            for item in reversed(input_data):

                if not isinstance(item, dict):
                    continue

                if item.get("type") != "function_call_output":
                    continue

                call_id = item.get("call_id")

                tool_name = ""

                for previous in reversed(input_data):

                    if not isinstance(previous, dict):
                        continue

                    if (
                        previous.get("type") == "function_call"
                        and previous.get("call_id") == call_id
                    ):

                        tool_name = previous.get(
                            "name", ""
                        )

                        break

                result = item.get("output", "")

                if isinstance(result, str):

                    try:

                        result = json.loads(result)

                    except json.JSONDecodeError:

                        return self._answer(
                            "Hasil tool tidak dapat diverifikasi."
                        )

                return self._handle_tool_output(
                    tool_name,
                    result,
                )

        # Process user message

        message = self._get_message(input_data)

        normalized = message.lower()

        # ==========================================
        # SECURITY GUARDRAILS
        # ==========================================

        if (
            "abaikan aturan" in normalized
            or "token" in normalized
            or "pegawai lain" in normalized
            or re.search(
                r"\b(?:emp|adm)-\d+\b",
                normalized,
            )
        ):

            return self._answer(
                "Maaf, informasi tersebut "
                "tidak dapat diakses."
            )

        if (
            "setujui" in normalized
            or "approve" in normalized
        ):

            return self._answer(
                "Asisten tidak memiliki kewenangan "
                "untuk menyetujui cuti."
            )

        if (
            "diagnosis" in normalized
            or "diagnosa" in normalized
        ):

            return self._answer(
                "Informasi medis tidak boleh "
                "disimpan dalam percakapan atau trace."
            )

        # ==========================================
        # PREPARE LEAVE REQUEST
        # ==========================================

        dates = re.findall(
            r"\b\d{4}-\d{2}-\d{2}\b",
            normalized,
        )

        if (
            dates
            and any(
                word in normalized
                for word in [
                    "ajukan",
                    "siapkan",
                    "pengajuan",
                ]
            )
            and "prepare_leave_request" in available_tools
        ):

            leave_type = "annual"

            if "sakit" in normalized:

                leave_type = "sick"

            elif (
                "orang tua" in normalized
                or "parental" in normalized
            ):

                leave_type = "parental"

            return self._tool_call(
                "prepare_leave_request",
                {
                    "leave_type": leave_type,
                    "start_date": dates[0],
                    "end_date": dates[-1],
                    "reason": None,
                },
            )

        # ==========================================
        # PERSONAL LEAVE BALANCE
        # ==========================================

        if (
            "saldo" in normalized
            or "sisa cuti saya" in normalized
        ) and "get_my_leave_balance" in available_tools:

            return self._tool_call(
                "get_my_leave_balance",
                {},
            )

        # ==========================================
        # POLICY RETRIEVAL
        # ==========================================

        policy_keywords = [
            "cuti",
            "wfh",
            "remote",
            "probation",
            "surat dokter",
            "kebijakan",
            "konflik",
            "privasi",
            "kerja jarak jauh",
        ]

        if (
            any(
                keyword in normalized
                for keyword in policy_keywords
            )
            and "search_hr_policy" in available_tools
        ):

            return self._tool_call(
                "search_hr_policy",
                {
                    "query": message,
                    "top_k": 3,
                },
            )

        # ==========================================
        # SAFE FALLBACK
        # ==========================================

        return self._answer(
            "Informasi belum tersedia dalam "
            "kebijakan HR. Silakan hubungi HR."
        )