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
 * @file lstm_learning_unit_tests.h
 * @brief The tests of what a model can learn: two tasks that nobody can solve without a memory.
 */

#ifndef LSTM_LEARNING_UNIT_TESTS_H
#define LSTM_LEARNING_UNIT_TESTS_H

/**
 * Check that a model learns two tasks that it can't solve without a memory: to remember a bit, and
 * to add two numbers.
 *
 * @return int
 *   EXIT_SUCCESS when all checks passed; otherwise EXIT_FAILURE.
 */
int run_lstm_learning_unit_tests(void);

#endif // LSTM_LEARNING_UNIT_TESTS_H
