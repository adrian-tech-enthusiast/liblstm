/**
 * @file lstm_model_unit_tests.h
 * @brief The tests of the model: its update, its limit, its predictions, and what it refuses.
 */

#ifndef LSTM_MODEL_UNIT_TESTS_H
#define LSTM_MODEL_UNIT_TESTS_H

/**
 * Check the model: its update, its limit, its predictions, and what it refuses.
 *
 * @return int
 *   EXIT_SUCCESS when all checks passed; otherwise EXIT_FAILURE.
 */
int run_lstm_model_unit_tests(void);

#endif // LSTM_MODEL_UNIT_TESTS_H
