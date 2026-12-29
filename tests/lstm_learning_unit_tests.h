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
