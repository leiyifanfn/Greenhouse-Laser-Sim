"""Keep ROS entities alive until executor callbacks and receivers have stopped."""
import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.signals import SignalHandlerOptions

def run_node(factory, args=None, executor_factory=None):

    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = executor = None
    try:
        node = factory()
        executor = (executor_factory(node) if executor_factory else
                    SingleThreadedExecutor(context=node.context))
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            if executor is not None:
                executor.shutdown()
                executor.remove_node(node)
            if node is not None:
                node.destroy_node()
        finally:
            rclpy.try_shutdown()
