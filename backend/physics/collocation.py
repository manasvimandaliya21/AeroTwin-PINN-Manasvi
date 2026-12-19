
import torch


def generate_collocation_points(number_of_points=2000):

    # Generate random spatial coordinates
    x = torch.rand(number_of_points, 1)
    y = torch.rand(number_of_points, 1)
    z = torch.rand(number_of_points, 1)

    # Generate normalized time between 0 and 1
    t = torch.rand(number_of_points, 1)

    # Combine all coordinates
    coordinates = torch.cat(
        [x, y, z, t],
        dim=1
    )

    return coordinates


if __name__ == "__main__":

    points = generate_collocation_points()

    print("Collocation points generated successfully!")
    print("Shape:", points.shape)
    print("\nFirst 5 points:")
    print(points[:5])
