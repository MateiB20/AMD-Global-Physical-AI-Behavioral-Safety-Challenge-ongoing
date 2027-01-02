"""CPU baseline using inference-available RGB, depth and robot telemetry only."""
import ast
from pathlib import Path
from src.features.dataset_paths import observation_path
from src.features.motion_features import acceleration_features
import argparse, json
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import train_test_split, KFold
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler
from skrebate import ReliefF
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Variable
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.multioutput import MultiOutputRegressor
from catboost import CatBoostRegressor


def closest_approach(
    robot_position,
    robot_velocity,
    human_position,
    human_velocity,
    horizon
):
    r = human_position - robot_position
    v = human_velocity - robot_velocity

    denominator = np.dot(v, v)

    if denominator < 1e-8:
        t_cpa = 0.0
    else:
        t_cpa = -np.dot(r, v) / denominator

    t_cpa = np.clip(t_cpa, 0, horizon)

    d_cpa = np.linalg.norm(r + t_cpa * v)

    return t_cpa, d_cpa

def depth_to_3d(depth, intrinsics):
    fx = intrinsics[0, 0]
    fy = intrinsics[1, 1]

    cx = intrinsics[0, 2]
    cy = intrinsics[1, 2]

    height, width = depth.shape

    u, v = np.meshgrid(
        np.arange(width),
        np.arange(height)
    )

    X = (u - cx) * depth / fx
    Y = (v - cy) * depth / fy
    Z = depth

    return np.stack([X, Y, Z], axis=-1)

"""
class RobotNN(nn.Module):
    def __init__(self, inputSize, hiddenSize):
        super(RobotNN, self).__init__()
        self.fc1 = nn.Linear(inputSize, hiddenSize)
        self.fc2 = nn.Linear(hiddenSize, 9)

    def forward(self, x):
        x = torch.relu(self.fc1(x))  # ReLU activation
        x = torch.sigmoid(self.fc2(x))
        return x

def trainModel(model, trainLoader, lossFunc, optimizer, epochs):
    #For each epoch:
    #    Iterate through the train_loader to get batches of data.
    #    For each batch:
    #    Clear the gradients of the optimizer.
    #    Pass the input batch through the model to obtain predictions.
    #    Calculate the loss using the provided loss function.
    #    Backpropagate the loss to compute gradients.
    #    Update the model parameters using the optimizer.
    for epoch in range(epochs):
        for batchX, batchY in trainLoader:
            optimizer.zero_grad()
            outputs = model(batchX)
            loss = lossFunc(outputs, batchY)
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch + 1}/{epochs}], loss: {loss.item():.4f}')

def evaluateModel(model, XTest, yTest):
    # Set the model to evaluation mode, disabling dropout and batch normalization
    model.eval()
    with torch.no_grad():
        # Pass the test inputs through the model to obtain outputs (predictions)
        outputs =  model(XTest)
        error = torch.sqrt(torch.mean((outputs - yTest) ** 2))
    return error.item()
"""


def relief_feature_importance(X, y, k=5):
    all_weights = []
    for target_index in range(y.shape[1]):
        relief = ReliefF(
            n_features_to_select=X.shape[1],
            n_neighbors=k,
            n_jobs=4
        )
        relief.fit(X, y[:, target_index])
        all_weights.append(relief.feature_importances_)
    return np.mean(all_weights, axis=0)

def recursive_feature_elimination(X, y, it, iv):
    percent = [1.0, 0.9, 0.7, 0.6, 0.5, 0.4, 0.3, 0.1]
    num_features = X.shape[1]
    remaining_features = np.arange(num_features)
    results = []
    for p in percent:
        num_to_keep = max(1, int(p * num_features))
        while len(remaining_features) > num_to_keep:
            XX = X[:, remaining_features]
            weights = relief_feature_importance(XX[it], y[it], k=5)
            num_to_remove = min(10,len(remaining_features) - num_to_keep)
            worst_indices = np.argsort(weights)[:num_to_remove]
            remaining_features = np.delete(remaining_features, worst_indices)
            print(f"Remaining: {len(remaining_features)}")
        XX = X[:, remaining_features]
        model = make_model().fit(XX[it], y[it])
        pred = model.predict(XX[iv])
        for i, target in enumerate(TARGETS):
            error = rmse(y[iv, i], pred[:, i])
            prior = np.full(len(iv), y[it, i].mean())
            prior_error = rmse(y[iv, i], prior)
            print(
                f"{target}: "
                f"RMSE={error:.6f}, "
                f"Baseline={prior_error:.6f}"
            )
        error = rmse(y[iv], pred)
        print(
            f"Keeping {p * 100:.0f}% features. "
            f"Features: {len(remaining_features)}, "
            f"RMSE: {error:.8f}"
        )
        results.append({
            "percent": p * 100,
            "features": len(remaining_features),
            "validation_rmse": error,
            "selected_features": remaining_features.tolist()
        })
    return results

TARGETS=[f'risk_{a}_{h}s' for a in ('forward','slow','stop') for h in (1,2,3)]



class HumanCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(4, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(16, 24, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(24, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(32 * 3 * 4 + 12, 3)

    def forward(self, x, camera):
        x = self.pool(torch.relu(self.conv(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.pool(torch.relu(self.conv3(x)))
        x = self.pool(torch.relu(self.conv4(x)))
        x = torch.flatten(x, 1)
        x = torch.cat([x, camera], dim=1)
        return self.fc(x)



def prepare_cnn_input(z):
    rgb = z["rgb"][:, ::4, ::4, :].astype(np.float32) / 255.0
    depth = z["depth"][:, ::4, ::4].astype(np.float32)
    depth = np.clip(np.nan_to_num(depth), 0, 10) / 10.0
    images = np.concatenate([rgb, depth[:, :, :, None]], axis=3)
    images = images.transpose(0, 3, 1, 2)
    camera = z["camera_to_episode"][:, :3, :].reshape(9, 12)
    return torch.tensor(images), torch.tensor(camera, dtype=torch.float32)


def human_dataset(table, root):

    all_images = []
    all_cameras = []
    all_human_positions = []
    for path in table["sequence_path"]:
        path = observation_path(root, path)
        with np.load(path) as z:
            images, camera = prepare_cnn_input(z)
        annotation_path = (
            path.parent.parent / "annotations"
            / path.name
        )
        with np.load(annotation_path) as annotation:
            positions = annotation["human_position_episode"]
        all_images.append(images)
        all_cameras.append(camera)
        all_human_positions.append(
            torch.tensor(positions, dtype=torch.float32)
        )
    return TensorDataset(
        torch.cat(all_images),
        torch.cat(all_cameras),
        torch.cat(all_human_positions)
    )


def train_human_cnn(train_csv):
    train_csv = Path(train_csv)
    table = pd.read_csv(train_csv)
    it, iv = train_test_split(
        np.arange(len(table)),
        test_size=0.2,
        random_state=41
    )
    train_data = human_dataset(table.iloc[it], train_csv.parent)
    val_data = human_dataset(table.iloc[iv], train_csv.parent)
    train_loader = DataLoader(
        train_data, batch_size=32, shuffle=True
    )
    torch.manual_seed(41)
    cnn = HumanCNN()
    optimizer = optim.Adam(cnn.parameters(), lr=0.001)
    loss_function = nn.MSELoss()
    best_rmse = float("inf")
    for epoch in range(20):
        cnn.train()
        for images, camera, positions in train_loader:
            optimizer.zero_grad()
            predictions = cnn(images, camera)
            loss = loss_function(predictions, positions)
            loss.backward()
            optimizer.step()
        cnn.eval()
        with torch.no_grad():
            images, camera, positions = val_data.tensors
            predictions = cnn(images, camera)
            val_rmse = torch.sqrt(
                loss_function(predictions, positions)
            )
        print(f"Epoch {epoch + 1}: Validation RMSE = {val_rmse.item():.6f}")
        if val_rmse.item() < best_rmse:
            best_rmse = val_rmse.item()
            torch.save(cnn.state_dict(), Path(__file__).resolve().parents[2] / "models" / "human_cnn_v3.pth")





cnn = None
def predict_human_positions(z):
    global cnn
    if cnn is None:
        cnn = HumanCNN()
        cnn.load_state_dict(
            torch.load(Path(__file__).resolve().parents[2] / "models" / "human_cnn_v3.pth", map_location="cpu")
        )
        cnn.eval()
    images, camera = prepare_cnn_input(z)
    with torch.no_grad():
        positions = cnn(images, camera)
    return positions.numpy()



def features(path, *, acceleration=False):
    with np.load(path,allow_pickle=False) as z:
        # Three causal frames, tiled image statistics, changes and complete telemetry.
        #depth=z['depth'][[0,4,8],::4,::4].astype(np.float32)
        #rgb=z['rgb'][[0,4,8],::4,::4].astype(np.float32)/255.

        # Five causal frames, tiled image statistics, changes and complete telemetry.
        depth=z['depth'][[0,2,4,6,8],::4,::4].astype(np.float32)
        rgb=z['rgb'][[0,2,4,6,8],::4,::4].astype(np.float32)/255.
        camera_positions = z['camera_to_episode'].astype(np.float32)[:, :3, 3]
        distances = []
        timestamps = z["timestamps_relative"]
        for i in range(1, len(camera_positions)):
            dx = camera_positions[i, 0] - camera_positions[i - 1, 0]
            dy = camera_positions[i, 1] - camera_positions[i - 1, 1]
            dz = camera_positions[i, 2] - camera_positions[i - 1, 2]
            distance = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
            distances.append(distance)
        time_intervals = np.diff(timestamps)
        speeds = distances / time_intervals


        human_positions = predict_human_positions(z)

        # Current positions
        robot_position = camera_positions[-1]
        human_position = human_positions[-1]

        # Time between the latest two frames
        delta_t = timestamps[-1] - timestamps[-2]

        # Robot velocity vector
        robot_velocity = (
                                 camera_positions[-1] - camera_positions[-2]
                         ) / delta_t

        # Human velocity vector
        human_velocity = (
                                 human_positions[-1] - human_positions[-2]
                         ) / delta_t

        # Human speed
        human_speed = np.linalg.norm(human_velocity)

        # Human movement direction
        human_direction = (
                human_velocity / max(human_speed, 0.001)
        )

        # Current relative position
        relative_position = human_position - robot_position

        # Current relative velocity
        relative_velocity = human_velocity - robot_velocity

        # Current separation
        human_distance = np.linalg.norm(relative_position)

        human_features = []

        human_features.extend(human_velocity)
        human_features.extend(human_direction)
        human_features.append(human_speed)

        human_features.extend(relative_position)
        human_features.extend(relative_velocity)
        human_features.append(human_distance)

        trajectory_features = []

        for multiplier in [1.0, 0.35, 0.0]:

            action_velocity = robot_velocity * multiplier

            for horizon in [1, 2, 3]:
                # Predicted human position
                future_human_position = (
                        human_position + human_velocity * horizon
                )

                # Predicted robot position
                future_robot_position = (
                        robot_position + action_velocity * horizon
                )

                # Separation at the end of the horizon
                separation = np.linalg.norm(
                    future_human_position -
                    future_robot_position
                )

                # Closest approach within the horizon
                t_cpa, d_cpa = closest_approach(
                    robot_position,
                    action_velocity,
                    human_position,
                    human_velocity,
                    horizon
                )

                trajectory_features.extend([
                    separation,
                    t_cpa,
                    d_cpa
                ])



        # Five causal frames, tiled image statistics, changes and complete telemetry with less downsampling.
        #depth=z['depth'][[0,2,4,6,8],::2,::2].astype(np.float32)
        #rgb=z['rgb'][[0,2,4,6,8],::2,::2].astype(np.float32)/255.

        # All frames, tiled image statistics, changes and complete telemetry.
        #depth=z['depth'][:,::2,::2].astype(np.float32)
        #rgb=z['rgb'][:,::2,::2].astype(np.float32)/255.

        # Five causal frames biased towards later frames, tiled image statistics, changes and complete telemetry.
        #depth=z['depth'][[0,2,6,7,8],::4,::4].astype(np.float32)
        #rgb=z['rgb'][[0,2,6,7,8],::4,::4].astype(np.float32)/255.

        """
        blocks=[]
        for r in range(4):
            for c in range(4):
                d=depth[:,r*12:(r+1)*12,c*16:(c+1)*16]
                color=rgb[:,r*12:(r+1)*12,c*16:(c+1)*16]
                blocks.append(np.quantile(d,[.1,.5,.9],axis=(1,2)).ravel())
                blocks.append(color.mean((1,2)).ravel())
                blocks.append(color.std((1,2)).ravel())
        """
        """
        # turns that array into 16 features, one average depth-change value for each region of the image.
        blocks.extend([z['telemetry'].ravel(),z['angular_velocity'].ravel(),
                       (depth[-1]-depth[0]).reshape(4,12,4,16).mean((1,3)).ravel(),
                       z['camera_to_episode'][:, :3, :].ravel()])
        """
        """
        changes = np.diff(depth, axis=0)
        changes = changes.reshape(len(changes), 4, 12, 4, 16)
        change_features_mean = changes.mean(axis=(2, 4)).ravel()
        change_features_min = changes.min(axis=(2, 4)).ravel()

        # turns that array into 128 features, one average depth-change value for each region of the image but using both minimum and mean at multiple times.
        blocks.extend([
            z['telemetry'].ravel(),
            z['angular_velocity'].ravel(),
            change_features_min,
            change_features_mean,
            z['camera_to_episode'][:, :3, :].ravel()
        ])
        """

        blocks = []
        ttc_features = []
        block_h = depth.shape[1] // 4
        block_w = depth.shape[2] // 4
        for r in range(4):
            for c in range(4):
                d = depth[:, r * block_h:(r + 1) * block_h, c * block_w:(c + 1) * block_w]
                #color = rgb[:, r * block_h:(r + 1) * block_h, c * block_w:(c + 1) * block_w]
                #blocks.append(np.quantile(d, [.1, .5, .9], axis=(1, 2)).ravel())

                #Q90 removal
                blocks.append(np.quantile(d, [.1, .5], axis=(1, 2)).ravel())

                # Could potentially remove
                #blocks.append(color.mean((1, 2)).ravel())
                #blocks.append(color.std((1, 2)).ravel())

                latest_depth = np.quantile(d[-1], 0.1)
                previous_depth = np.quantile(d[-2], 0.1)

                # Existing successful TTC features
                ttc_forward = latest_depth / max(speeds[-1], 0.001)
                ttc_slow = latest_depth / max(speeds[-1] * 0.35, 0.001)

                # New closing velocity TTC
                delta_t = timestamps[8] - timestamps[6]

                closing_velocity = (previous_depth - latest_depth) / delta_t

                ttc_closing = latest_depth / max(closing_velocity, 0.001)

                ttc_features.extend([
                    min(ttc_forward, 10.0),
                    min(ttc_slow, 10.0),
                    min(ttc_closing, 10.0),
                    closing_velocity
                ])
                for horizon in [1, 2, 3]:
                    clearance_forward = (
                            latest_depth - speeds[-1] * horizon
                    )

                    clearance_slow = (
                            latest_depth - speeds[-1] * 0.35 * horizon
                    )

                    ttc_features.extend([
                        clearance_forward,
                        clearance_slow
                    ])

                """
                # Estimate obstacle movement independently
                # of the robot's forward movement
                obstacle_velocity = speeds[-1] - closing_velocity

                # Relative closing velocity under each action
                relative_forward = speeds[-1] - obstacle_velocity

                relative_slow = speeds[-1] * 0.35 - obstacle_velocity

                relative_stop = -obstacle_velocity

                # Action-specific relative TTC
                ttc_relative_slow = latest_depth / max(
                    relative_slow, 0.001
                )

                ttc_relative_stop = latest_depth / max(
                    relative_stop, 0.001
                )

                ttc_features.extend([
                    min(ttc_relative_slow, 10.0),
                    min(ttc_relative_stop, 10.0)
                ])
                """
                """
                for latest_depth in depth_values:
                    ttc_forward = latest_depth / max(speeds[-1], 0.001)
                    ttc_slow = latest_depth / max(speeds[-1] * 0.35, 0.001)

                    ttc_features.extend([
                        min(ttc_forward, 10.0),
                        min(ttc_slow, 10.0)
                    ])
                latest_depth = np.quantile(d[-1], 0.1)

                ttc_forward = latest_depth / max(speeds[-1], 0.001)
                ttc_slow = latest_depth / max(speeds[-1] * 0.35, 0.001)

                ttc_features.extend([
                    min(ttc_forward, 10.0),
                    min(ttc_slow, 10.0)
                ])

                depth_values = [
                    np.quantile(d[-1], 0.1),
                    d[-1].mean(), #overall proximity of surfaces
                    #d[-1].min() #closest observed surface.
                ]

                for latest_depth in depth_values:
                    ttc_forward = latest_depth / max(speeds[-1], 0.001)
                    ttc_slow = latest_depth / max(speeds[-1] * 0.35, 0.001)

                    ttc_features.extend([
                        min(ttc_forward, 10.0),
                        min(ttc_slow, 10.0)
                    ])
                """

        # Changes for the 9 frames
        changes = np.diff(depth, axis=0)
        changes = changes.reshape(len(changes), 4, block_h, 4, block_w)

        # Changes for recent emphasis frames selection
        """
        frames = np.array([0, 2, 6, 7, 8])
        intervals = np.diff(frames)
        changes = np.diff(depth, axis=0)
        changes = changes / intervals[:, None, None]
        changes = changes.reshape(len(changes), 4, block_h, 4, block_w)
        """
        change_features_mean = changes.mean(axis=(2, 4)).ravel()
        change_features_min = changes.min(axis=(2, 4)).ravel()
        # turns that array into 256 features, one average depth-change value for each region of the image but using both minimum and mean at multiple times.
        speed_features = np.array([
            speeds.mean(),
            #speeds.std(),
            speeds.min()#,
            #speeds.max(),
            #speeds[-1],
            #speeds[-1] - speeds[0]
        ])



        geometry_features = []
        intrinsics = z["intrinsics"]
        for frame in [0, 2, 4, 6, 8]:
            points = depth_to_3d(
                z["depth"][frame],
                intrinsics
            )
            X = points[:, :, 0]
            Y = points[:, :, 1]
            Z = points[:, :, 2]
            mask = (
                    (np.abs(X) < 0.3) &
                    (Z > 0) &
                    np.isfinite(Z)
            )
            corridor_depth = Z[mask]
            if corridor_depth.size > 0:
                geometry_features.extend([
                    np.quantile(corridor_depth, 0.1),
                    np.quantile(corridor_depth, 0.5)
                ])
            else:
                geometry_features.extend([10.0, 10.0])



        blocks.extend([
            z['telemetry'].ravel(),
            z['angular_velocity'].ravel(),
            change_features_min,
            change_features_mean,
            z['camera_to_episode'][:, :3, :].ravel(),
            speeds,
            speed_features,
            np.array(ttc_features),
            np.array(human_features),
            np.array(trajectory_features)
            #np.array(geometry_features)
        ])
        if acceleration:
            blocks.append(acceleration_features(
                timestamps, z["telemetry"][:, :3], human_positions
            ))
        return np.concatenate(blocks).astype(np.float32)

def matrix(table, root, *, acceleration=False):
    result=[]
    for i,path in enumerate(table['sequence_path']):
        result.append(features(observation_path(root, path), acceleration=acceleration))
        if (i+1)%400==0: print('Features:',i+1,'/',len(table),flush=True)
    return np.stack(result)

def rmse(y,p):
    return float(np.sqrt(np.mean(np.square(np.asarray(y,dtype=np.float64)-p))))

def ensemble_tests(X, y, it, iv):
    model_et = ExtraTreesRegressor(
        n_estimators=256,
        min_samples_leaf=3,
        max_features=0.8,
        n_jobs=4,
        random_state=41
    )

    model_cb = CatBoostRegressor(
        iterations=709,
        depth=4,
        learning_rate=0.03,
        l2_leaf_reg=5,
        loss_function="MultiRMSE",
        random_seed=41,
        thread_count=4,
        verbose=100
    )

    model_et.fit(X[it], y[it])
    model_cb.fit(X[it], y[it])

    pred_et = model_et.predict(X[iv])
    pred_cb = model_cb.predict(X[iv])

    percentages = np.linspace(0, 1, 11)
    results = []
    for p in percentages:
        pred = p * pred_et + (1 - p) * pred_cb

        pred = np.clip(pred, 0, 1)

        error = rmse(y[iv], pred)

        print(
            f"ExtraTrees: {p * 100:.0f}%, "
            f"CatBoost: {(1-p) * 100:.0f}%, "
            f"RMSE: {error:.8f}"
        )

        results.append({
            "ExtraTrees": round(p * 100),
            "CatBoost": round((1-p) * 100),
            "validation_rmse": error
        })

    return results

class EnsembleRegressor:
    def __init__(self):
        self.et = ExtraTreesRegressor(
            n_estimators=256,
            min_samples_leaf=3,
            max_features=0.8,
            n_jobs=4,
            random_state=41
        )

        self.cb = CatBoostRegressor(
            iterations=709,
            depth=4,
            learning_rate=0.03,
            l2_leaf_reg=5,
            loss_function="MultiRMSE",
            random_seed=41,
            thread_count=4,
            verbose=100
        )

    def fit(self, X, y):
        self.et.fit(X, y)
        self.cb.fit(X, y)
        return self

    def predict(self, X):
        pred_et = self.et.predict(X)
        pred_cb = self.cb.predict(X)
        predictions = (
                0.6 * pred_et +
                0.4 * pred_cb
        )
        return np.clip(predictions, 0, 1)

def make_model():
    return EnsembleRegressor()

def train(train_csv, output):
    train_csv=Path(train_csv)
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)

    table=pd.read_csv(train_csv)
    X=matrix(table,train_csv.parent)

    y=table[TARGETS].to_numpy()
    it,iv=train_test_split(np.arange(len(y)),test_size=.2,random_state=41)



    """
    results = ensemble_tests(X, y, it, iv)

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        output / "ensemble_results.csv",
        index=False
    )

    print(results_df)

    return results
    """

    """
    #relief feature elimination tests
    np.arange(len(y))
    results = recursive_feature_elimination(X, y, it, iv)
    results_df = pd.DataFrame(results)
    results_df.to_csv( output / "rfe_results.csv", index=False)
    print(results_df.drop(columns=["selected_features"]))
    return results
    """
    # Final ensemble training (all 697 features).
    remaining_features = np.arange(X.shape[1])
    print("Selected features:", len(remaining_features))
    model = make_model().fit(X[it], y[it])

    pred_et = model.et.predict(X[iv])
    pred_cb = model.cb.predict(X[iv])
    results = []
    for p in np.linspace(0, 1, 11):
        error = rmse(y[iv], np.clip(p * pred_et + (1-p) * pred_cb, 0, 1))
        print(f"ExtraTrees: {p:.0%}, CatBoost: {1-p:.0%}, RMSE: {error:.8f}")
        results.append({"ExtraTrees": round(p*100), "CatBoost": round((1-p)*100), "validation_rmse": error})
    pd.DataFrame(results).to_csv(output / "ensemble_results.csv", index=False)
    pred=model.predict(X[iv])
    prior=np.broadcast_to(y[it].mean(0),y[iv].shape)
    metrics={'validation_rows':len(iv),'validation_rmse':rmse(y[iv],pred),'train_prior_rmse':rmse(y[iv],prior),
             'all_zero_rmse':rmse(y[iv],np.zeros_like(pred)), 'features':X.shape[1],
             'validation_seed':41,'train_rows':len(table)}
    print(json.dumps(metrics,indent=2),flush=True)
    pd.DataFrame({'ID':table.iloc[iv]['ID'].to_numpy(),'fold':'validation'}).to_csv(output/'validation_ids.csv',index=False)
    pd.DataFrame(pred,columns=TARGETS).to_csv(output/'validation_predictions.csv',index=False)
    (output/'validation_metrics.json').write_text(json.dumps(metrics,indent=2))
    # All released Train is permissible after local validation. No Test reads here.
    model=make_model().fit(X,y)
    """
    best_iterations = model.tree_count_
    print("Selected number of trees:", best_iterations)
    model = make_model()
    model.set_params(iterations=best_iterations)
    model.fit(X, y)
    """

    model_data = {
        "model": model,
        "selected_features": remaining_features
    }
    joblib.dump(model_data, output/'baseline.joblib')
    #joblib.dump(model, output / 'baseline.joblib')
    return model_data
    #return model

def predict(model_data, test_csv, output):
    test_csv = Path(test_csv)
    table = pd.read_csv(test_csv)
    X = matrix(table, test_csv.parent)
    if isinstance(model_data, dict):
        model = model_data["model"]
        remaining_features = model_data["selected_features"]
        X = X[:, remaining_features]
    else:
        model = model_data
    pred = model.predict(X)
    if not (np.isfinite(pred).all() and ((0 <= pred) & (pred <= 1)).all()):
        raise ValueError('Invalid predictions')
    sub = pd.DataFrame(pred, columns=TARGETS)
    sub.insert(0, 'ID', table['ID'].to_numpy())
    sub.to_csv(output, index=False)

    return sub

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--train',type=Path)
    p.add_argument('--model',type=Path)
    p.add_argument('--test',type=Path)
    p.add_argument('--output',type=Path,default=Path('outputs'))
    a=p.parse_args()
    print(a.train)
    print(a.model)
    print(a.test)
    print(a.output)
    a.output.mkdir(parents=True,exist_ok=True)

    if a.model:
        model = joblib.load(a.model)
    else:
        #model = train(a.train, a.output)[0]
        model = train(a.train, a.output)
    if a.test:
        predict(model,a.test,a.output/'Submission.csv')
