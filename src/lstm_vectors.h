/*
  +----------------------------------------------------------------------+
  | Copyright 2024-2026 Adrián Morelos                                   |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file lstm_vectors.h
 * @brief Several vectors that are created together: those of a step, and those of the backward
 *   pass.
 */

#ifndef LSTM_VECTORS_H
#define LSTM_VECTORS_H

#include <stddef.h>
#include <matrixmath.h>

/**
 * Create a vector of zeros for each of some places.
 *
 * @param struct vector **const *places
 *   Where each vector goes. It is NULL there when the memory is missing.
 * @param size_t place_count
 *   How many places there are.
 * @param int value_count
 *   How many numbers each vector has.
 *
 * @return int
 *   0 on success; otherwise 1. The caller frees the vectors that are there, also after a failure.
 */
int lstm_internal_create_vectors(struct vector **const *places, size_t place_count, int value_count);

#endif // LSTM_VECTORS_H
