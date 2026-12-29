/**
 * @file lstm_gradient_unit_tests.h
 * @brief The tests of the gradient: against numbers that are known, against small differences of
 *   the loss, and at its limit.
 */

#ifndef LSTM_GRADIENT_UNIT_TESTS_H
#define LSTM_GRADIENT_UNIT_TESTS_H

/**
 * Run the tests of the gradients.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed; otherwise EXIT_FAILURE.
 */
int run_lstm_gradient_unit_tests(void);

#endif // LSTM_GRADIENT_UNIT_TESTS_H
