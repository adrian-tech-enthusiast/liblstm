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
 * @file lstm_vectors.c
 * @brief Several vectors that are created together. A step has twelve of them, and the backward
 *   pass seven: both ask here, and look once whether one is missing.
 */

#include "lstm_vectors.h"

/** {@inheritdoc} */
int lstm_internal_create_vectors(struct vector **const *places, size_t place_count, int value_count) {
  int missing_count = 0;
  for (size_t i = 0; i < place_count; i++) {
    *places[i] = vector_create(value_count);
    missing_count += (*places[i] == NULL) ? 1 : 0;
  }
  return (missing_count == 0) ? 0 : 1;
}
