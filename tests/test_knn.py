
import unittest
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from src.models.knn_from_scratch import (
    euclidean_distance,
    get_neighbors,
    predict_class,
    predict
)


class TestScratchKNN(unittest.TestCase):

    def setUp(self):
        self.X_train = np.array([
            [0, 0],
            [1, 1],
            [2, 2],
            [8, 8],
            [9, 9],
            [10, 10]
        ])

        self.y_train = np.array([0, 0, 0, 1, 1, 1])

    def test_euclidean_distance(self):
        self.assertAlmostEqual(
            euclidean_distance(
                np.array([0, 0]),
                np.array([3, 4])
            ),
            5.0
        )

    def test_zero_distance(self):
        point = np.array([2, 3])
        self.assertEqual(
            euclidean_distance(point, point), 0
        )

    def test_nearest_neighbors(self):
        neighbors = get_neighbors(
            self.X_train, np.array([0, 0]), 3
        )
        self.assertEqual(neighbors, [0, 1, 2])

    def test_majority_vote(self):
        self.assertEqual(
            predict_class([0, 1, 3], self.y_train),
            0
        )

    def test_class_one_prediction(self):
        self.assertEqual(
            predict_class([3, 4, 0], self.y_train),
            1
        )

    def test_multiple_predictions(self):
        X_test = np.array([[0, 1], [9, 10]])

        predictions = predict(
            self.X_train,
            self.y_train,
            X_test,
            k=3
        )

        np.testing.assert_array_equal(
            predictions, np.array([0, 1])
        )

    def test_k_equals_one(self):
        predictions = predict(
            self.X_train,
            self.y_train,
            np.array([[10, 10]]),
            k=1
        )

        np.testing.assert_array_equal(
            predictions, np.array([1])
        )

    def test_k_changes_prediction(self):
        X = np.array([[0], [2], [3]])
        y = np.array([0, 1, 1])
        query = np.array([[0]])

        self.assertEqual(predict(X, y, query, k=1)[0], 0)
        self.assertEqual(predict(X, y, query, k=3)[0], 1)

    def test_tie_breaking(self):
        self.assertEqual(
            predict_class([0, 3], self.y_train),
            0
        )

    def test_sklearn_equivalence(self):
        X_test = np.array([
            [0, 1],
            [2, 1],
            [8, 9],
            [9, 10]
        ])

        model = KNeighborsClassifier(
            n_neighbors=3,
            metric="euclidean",
            weights="uniform"
        )

        model.fit(self.X_train, self.y_train)

        scratch_predictions = predict(
            self.X_train,
            self.y_train,
            X_test,
            k=3
        )

        np.testing.assert_array_equal(
            scratch_predictions,
            model.predict(X_test)
        )


if __name__ == "__main__":
    unittest.main()

