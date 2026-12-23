"""Quick checks on small made-up data. Run: python -m unittest"""
import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from spatial_check import map_squares
from train_model import add_features, build


class HouseTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "latitude": [34.1, 34.9, 35.1], "longitude": [-118.2, -118.9, -118.2],
            "total_rooms": [100.0, 200.0, 300.0], "total_bedrooms": [20.0, np.nan, 60.0],
            "population": [50.0, 90.0, 120.0], "households": [10.0, 20.0, 30.0],
            "ocean_proximity": ["INLAND", "NEAR BAY", "INLAND"]})

    def test_ratios(self):
        row = add_features(self.df).iloc[0]
        self.assertEqual((row["rooms_per_household"], row["bedrooms_per_room"],
                          row["population_per_household"]), (10, 0.2, 5))

    def test_input_is_not_changed(self):
        before = self.df.copy()
        add_features(self.df)
        pd.testing.assert_frame_equal(self.df, before)

    def test_map_squares_group_neighbours(self):
        squares = map_squares(self.df).tolist()
        self.assertEqual(squares[0], squares[1])
        self.assertNotEqual(squares[0], squares[2])

    def test_pipeline_handles_blanks_and_new_categories(self):
        X = add_features(self.df)
        model = build(LinearRegression(), X).fit(X, [1.0, 2.0, 3.0])
        X["ocean_proximity"] = "ISLAND"
        self.assertTrue(np.isfinite(model.predict(X)).all())


if __name__ == "__main__":
    unittest.main()
