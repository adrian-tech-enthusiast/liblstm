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
 * @file lstm_cell_unit_tests.h
 * @brief The tests of the cell: its first weights, its passes, its update, and what it refuses.
 */

#ifndef LSTM_CELL_UNIT_TESTS_H
#define LSTM_CELL_UNIT_TESTS_H

/**
 * Run the tests of the cell.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed; otherwise EXIT_FAILURE.
 */
int run_lstm_cell_unit_tests(void);

#endif // LSTM_CELL_UNIT_TESTS_H
