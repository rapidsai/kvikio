/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

/// @file codec.hpp
/// @brief Umbrella header for the zero-allocation HTTP/1.1 codec.

#include "experimental/http/codec/chunked_decoder.hpp"
#include "experimental/http/codec/classify.hpp"
#include "experimental/http/codec/content_range.hpp"
#include "experimental/http/codec/fields.hpp"
#include "experimental/http/codec/iovec_sink.hpp"
#include "experimental/http/codec/message.hpp"
#include "experimental/http/codec/request_head.hpp"
#include "experimental/http/codec/response_parser.hpp"
