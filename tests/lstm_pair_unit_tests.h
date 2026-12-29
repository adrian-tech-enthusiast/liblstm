/**
 * @file lstm_pair_unit_tests.h
 * @brief The tests of the encoder-decoder: its answers, its gradient, its update, and what it
 *   refuses.
 */

#ifndef LSTM_PAIR_UNIT_TESTS_H
#define LSTM_PAIR_UNIT_TESTS_H

/**
 * Check the pair: its gradient, its update, its answers, and what it refuses.
 *
 * @return int
 *   EXIT_SUCCESS when all checks passed; otherwise EXIT_FAILURE.
 */
int run_lstm_pair_unit_tests(void);

#endif // LSTM_PAIR_UNIT_TESTS_H
