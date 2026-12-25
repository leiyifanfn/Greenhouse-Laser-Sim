#include <gazebo/gazebo_client.hh>
#include <gazebo/transport/transport.hh>
#include <gazebo/msgs/msgs.hh>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <fcntl.h>
#include <unistd.h>
#include <iomanip>
#include <map>
#include <mutex>
#include <sstream>
#include <thread>

namespace {
volatile std::sig_atomic_t stopped = 0;
void stop(int) { stopped = 1; }
FILE *output = nullptr;
std::mutex lock;
std::map<std::pair<std::string, std::string>, double> latest;
std::size_t received = 0, retained = 0;
void contacts(ConstContactsPtr &message) {
  std::lock_guard<std::mutex> guard(lock);
  ++received;
  for (const auto &contact : message->contact()) {
    std::string a = contact.collision1(), b = contact.collision2();
    if (a.find("ur5e_gripper::") == std::string::npos &&
        b.find("ur5e_gripper::") == std::string::npos) continue;
    if (a > b) std::swap(a, b);
    const double stamp = contact.time().sec()+contact.time().nsec()*1e-9;
    auto previous = latest.find({a, b});
    if (previous != latest.end() && stamp >= previous->second && stamp-previous->second < .02) continue;
    latest[{a, b}] = stamp;
    double depth = 0.;
    for (double value : contact.depth()) depth = std::max(depth, value);
    std::ostringstream line;
    line << std::setprecision(17) << "{\"kind\":\"contact\",\"sim_s\":" << stamp
         << ",\"a\":" << std::quoted(a) << ",\"b\":" << std::quoted(b)
         << ",\"max_depth_m\":" << depth << ",\"points\":" << contact.depth_size() << "}\n";
    const auto text = line.str();
    std::fwrite(text.data(), 1, text.size(), output);
    ++retained;
  }
  std::fflush(output);
}
}

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  const int fd = ::open(argv[1], O_WRONLY | O_CREAT | O_EXCL, 0600);
  if (fd < 0) return 2;
  output = ::fdopen(fd, "w");
  if (!output) { ::close(fd); return 2; }
  gazebo::client::setup();
  std::signal(SIGINT, stop);
  std::signal(SIGTERM, stop);
  auto node = gazebo::transport::NodePtr(new gazebo::transport::Node());
  node->Init("default");
  auto subscription = node->Subscribe("~/physics/contacts", contacts);
  while (!stopped) std::this_thread::sleep_for(std::chrono::milliseconds(50));
  subscription.reset();
  gazebo::client::shutdown();
  std::lock_guard<std::mutex> guard(lock);
  std::fprintf(output, "{\"kind\":\"summary\",\"transport_messages\":%zu,\"retained_contacts\":%zu,"
                       "\"passive_only\":true,\"per_pair_min_interval_s\":0.02}\n", received, retained);
  std::fflush(output);
  ::fsync(::fileno(output));
  std::fclose(output);
  return 0;
}
