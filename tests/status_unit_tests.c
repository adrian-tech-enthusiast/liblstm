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
 * @file status_unit_tests.c
 * @brief The tests of the sentences for the statuses.
 */

#include <stddef.h>
#include <test.h>
#include "../include/lstm_status_codes.h"
#include "status_unit_tests.h"

/**
 * A status and its sentence.
 */
struct status_case {

  /**
   * What it is, for the line of the check.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The status.
   *
   * @var enum lstm_status status.
   */
  enum lstm_status status;

  /**
   * Its sentence.
   *
   * @var const char *expected.
   */
  const char *expected;
};

/**
 * Every status, and the numbers right before and behind them, which are none.
 */
static const struct status_case status_cases[] = {
  {"the sentence for LSTM_OK", LSTM_OK, "It worked."},
  {"the sentence for LSTM_BAD_ARGUMENT", LSTM_BAD_ARGUMENT, "The call is wrong: something is missing, an option is out of its range, or a matrix has another size than it needs."},
  {"the sentence for LSTM_NO_MEMORY", LSTM_NO_MEMORY, "There is not enough memory."},
  {"the sentence for LSTM_NOT_FINITE", LSTM_NOT_FINITE, "A number that the program gave is NaN or infinite."},
  {"the sentence for LSTM_NO_PROBABILITY", LSTM_NO_PROBABILITY, "An expected output isn't a probability, or the probabilities of the classes of a step don't add up to 1."},
  {"the sentence for LSTM_RESULT_NOT_FINITE", LSTM_RESULT_NOT_FINITE, "An output, the loss, the gradient or a new weight isn't finite. A lower learning rate can help."},
  {"the sentence for LSTM_TOO_LARGE", LSTM_TOO_LARGE, "The sizes need more numbers than a size_t can count, or a file is larger than its limit."},
  {"the sentence for LSTM_WRONG_FORM", LSTM_WRONG_FORM, "The file isn't the file of a whole model, or of a whole pair."},
  {"the sentence for LSTM_READ_FAILED", LSTM_READ_FAILED, "The system refused to read a file."},
  {"the sentence for LSTM_WRITE_FAILED", LSTM_WRITE_FAILED, "The system refused to write a file, or a stream didn't take a text."},
  {"the sentence for LSTM_CALLBACK_FAILED", LSTM_CALLBACK_FAILED, "The generator of the program gave a number that isn't in [0, 1)."},
  {"the sentence for the number behind them", (enum lstm_status)(LSTM_CALLBACK_FAILED + 1), "This number is no status of liblstm."},
  {"the sentence for the number before them", (enum lstm_status)-1, "This number is no status of liblstm."},
};

/** {@inheritdoc} */
size_t run_status_unit_tests(void) {
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(status_cases) / sizeof(status_cases[0]); i++) {
    const char *text = lstm_status_text(status_cases[i].status);
    failures += unit_test_text(status_cases[i].name, text, status_cases[i].expected);
  }
  return failures;
}
