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
 * @file lstm_pair_file_unit_tests.h
 * @brief The tests of the file of an encoder-decoder: what comes back, and which files are refused.
 */

#ifndef LSTM_PAIR_FILE_UNIT_TESTS_H
#define LSTM_PAIR_FILE_UNIT_TESTS_H

/**
 * Check that a saved pair comes back bit for bit, and what is refused as a pair's file.
 *
 * @return int
 *   EXIT_SUCCESS when all checks passed; otherwise EXIT_FAILURE.
 */
int run_lstm_pair_file_unit_tests(void);

#endif // LSTM_PAIR_FILE_UNIT_TESTS_H
