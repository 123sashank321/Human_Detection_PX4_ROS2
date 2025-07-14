import asyncio
from mavsdk import System

async def get_position():
    drone = System()

    # Connect to the drone (default port for SITL or real drone)
    await drone.connect(system_address="udp://:14540")

    print("Waiting for drone to connect...")
    async for state in drone.core.connection_state():
        if state.is_connected:
            print("Drone connected!")
            break
    # Print position in body frame using odometry
    async for odometry in drone.telemetry.odometry():
        print(f"Body Frame Position: X={odometry.position_body.x_m:.2f} m, Y={odometry.position_body.y_m:.2f} m, Z={odometry.position_body.z_m:.2f} m")

if __name__ == "__main__":
    asyncio.run(get_position())
