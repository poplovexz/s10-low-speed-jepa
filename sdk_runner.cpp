// Offline pipe to the unmodified upstream S10PolicyRunner. No ROS or device I/O.
#include <limits>
#include <unordered_map>
#include "s10_policy_runner.hpp"

int main(int argc, char **argv) try {
    if (argc != 2) throw std::invalid_argument("Expected policy file");
    S10PolicyRunner runner("offline", argv[1]);
    runner.OnEnter();
    RobotBasicState state;
    UserCommand command{};
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    auto read = [](auto& values) {
        for (Eigen::Index i = 0; i < values.size(); ++i)
            if (!(std::cin >> values(i))) throw std::runtime_error("Incomplete record");
    };
    while (std::cin >> command.forward_vel_scale) {
        std::cin >> command.side_vel_scale >> command.turnning_vel_scale;
        read(state.base_omega);
        for (Eigen::Index i = 0; i < state.base_rot_mat.rows(); ++i)
            for (Eigen::Index j = 0; j < state.base_rot_mat.cols(); ++j)
                std::cin >> state.base_rot_mat(i, j);
        read(state.joint_pos);
        read(state.joint_vel);
        auto action = runner.getRobotAction(state, command);
        auto signals = action.ConvertToMat();
        if (!signals.allFinite()) throw std::runtime_error("Nonfinite SDK output");
        for (Eigen::Index col = 0; col < signals.cols(); ++col)
            for (Eigen::Index row = 0; row < signals.rows(); ++row)
                std::cout << signals(row, col) << ' ';
        std::cout << std::endl;
    }
    return std::cin.eof() ? EXIT_SUCCESS : EXIT_FAILURE;
} catch (const std::exception &err) {
    std::cerr << err.what() << std::endl;
    return EXIT_FAILURE;
}
