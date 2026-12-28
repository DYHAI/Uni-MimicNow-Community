---
title: README
sort: 1
lang: en
---
# QYRO ROS 2 SDK

QYRO Secondary Development SDK based on a decentralized **ROS 2 + FastDDS** architecture. Capabilities such as motion control, voice interaction, sensors, and hardware are provided through standard interfaces. Developed apps can be flexibly deployed on PCs, the Motion Control Board, or the Brain Board to access robot capability interfaces.

---

## 1. SDK Directory Structure

```
<SDK>/
├── README_en.md                                        # This file
├── docs/                                               # Documentation directory
│   └── en/                                             # English documentation
│       ├── sdk-quick-start-and-integration-guide.md    # Detailed Development and Integration Guide (required)
│       ├── api-specification.md                        # Service/Topic API Definitions & Parameters Manual
│       ├── friendly-user-statement.md                  # Friendly User Statement (required)
│       └── CHANGELOG.md                                # Version change history
├── aimdk_msgs/                                         # Interface Message Package (ROS2 msg/srv Definitions)
│   ├── agent/                                          # AI Agent Layer
│   │   ├── msg/                                        #   ASR / TTS / Face / Denoised Audio / KWS / VAD / NLU messages
│   │   └── srv/                                        #   Forced Wake / Wake Suppression / Voice Chain Gating services
│   ├── config/                                         # SDK Default FastDDS Communication Configuration
│   ├── env-hooks/                                      # Environment hooks automatically loaded by colcon setup
│   ├── common/                                         # Task response and basic type definitions
│   ├── hal/                                            # Hardware Abstraction layer
│   │   ├── audio/                                      #   Audio capture / playback
│   │   ├── camera/                                     #   Camera image
│   │   │   ├── msg/                                    #     JPEG Image messages
│   │   │   └── srv/                                    #     Photo capture service
│   │   ├── msg/                                        #   BMS / Touch / joint, and other status messages
│   │   └── srv/                                        #   LED strip / servo / power / audio stop, and other hardware control services
│   ├── interaction/                                    # Interaction layer
│   │   ├── msg/                                        #   TTS Request / response / priority / Functional layer task status
│   │   └── srv/                                        #   Emotion playback / TTS and voice announcement / Map building / Navigation / Relocalization
│   ├── map_manager/                                    # Map Management Layer
│   │   ├── msg/                                        #   Map building / Relocalization
│   │   └── srv/                                        #   Map / waypoint
│   ├── mc/                                             # Motion Control layer
│   │   ├── action/                                     #   Action definition / action state / action command
│   │   └── motion/                                     #   Movement speed / preset motion / custom joint control command
│   ├── pnc/                                            # Planning and control layer
│   │   └── msg/                                        #   Navigation algorithm status and anomaly code
│   └── sm/                                             # System Management layer
│       └── srv/                                        #   System state transition
└── examples/                                           # Scenario-based examples
    ├── cpp/                                            # C++ examples (including CMakeLists.txt / package.xml)
    ├── opencv/                                         # OpenCV source package (built locally by the user)
    ├── python/                                         # Python examples
    └── ruckig_for_qyro/                                # Ruckig Source package (for building C++/Python examples)
```

---

## 2. Quick Navigation

If you are using the SDK for the first time or need to perform environment configuration and verification, please go to:

👉 **[SDK Quick Start and Integration Guide](./docs/en/sdk-quick-start-and-integration-guide.md)**

This guide walks you through the following operations:
1. **System Architecture Overview**: Understand the robot's hardware and software topology, as well as its underlying communication network components.
2. **Quick Start**: Complete network configuration on the development PC, check the system environment, and compile and run the SDK.
3. **Native Tool Debugging**: Use native `ros2 topic/service` commands to verify data interaction with the robot.
4. **Hands-on System Integration**: Guide Python and C++ developers on creating new modules within the SDK, or properly integrating the SDK into existing projects to develop apps.
5. **Troubleshooting Common Issues**: Learn how to quickly troubleshoot core issues such as invisible nodes, data communication timeouts, and compilation errors.

To check the interface definitions, please go to:

👉 **[API Specification](./docs/en/api-specification.md)**

---

## 3. Safety and Liability Statement

Secondary development involves direct control of hardware. Before developing any motor control functionality, **you must read and agree to** the following statement:

👉 **[Friendly User Statement](./docs/en/friendly-user-statement.md)**
