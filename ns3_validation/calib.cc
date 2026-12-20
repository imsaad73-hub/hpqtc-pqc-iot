// Link calibration: PRR of unacknowledged frames vs. path loss in ns-3 lr-wpan.
#include "ns3/core-module.h"
#include "ns3/lr-wpan-module.h"
#include "ns3/spectrum-module.h"
#include "ns3/propagation-module.h"
#include "ns3/mobility-module.h"
#include <iostream>
using namespace ns3;
using namespace ns3::lrwpan;
static uint32_t g_rx = 0;
void Rx(McpsDataIndicationParams p, Ptr<Packet> pkt) { g_rx++; }
int main(int argc, char** argv) {
  double lossMin = 95, lossMax = 115, step = 0.5; uint32_t psdu = 127, N = 2000; double sens = -106.58;
  CommandLine cmd; cmd.AddValue("psdu","",psdu); cmd.AddValue("N","",N); cmd.AddValue("sens","",sens); cmd.Parse(argc, argv);
  std::cout << "loss,prr" << std::endl;
  for (double L = lossMin; L <= lossMax + 1e-9; L += step) {
    g_rx = 0;
    Ptr<SingleModelSpectrumChannel> ch = CreateObject<SingleModelSpectrumChannel>();
    Ptr<MatrixPropagationLossModel> ml = CreateObject<MatrixPropagationLossModel>();
    ml->SetDefaultLoss(L);
    ch->AddPropagationLossModel(ml);
    ch->SetPropagationDelayModel(CreateObject<ConstantSpeedPropagationDelayModel>());
    Ptr<Node> n0 = CreateObject<Node>(), n1 = CreateObject<Node>();
    Ptr<LrWpanNetDevice> d0 = CreateObject<LrWpanNetDevice>(), d1 = CreateObject<LrWpanNetDevice>();
    d0->SetAddress(Mac16Address("00:01")); d1->SetAddress(Mac16Address("00:02"));
    d0->SetChannel(ch); d1->SetChannel(ch); n0->AddDevice(d0); n1->AddDevice(d1);
    d0->GetPhy()->SetRxSensitivity(sens); d1->GetPhy()->SetRxSensitivity(sens);
    Ptr<ConstantPositionMobilityModel> m0 = CreateObject<ConstantPositionMobilityModel>(), m1 = CreateObject<ConstantPositionMobilityModel>();
    m0->SetPosition(Vector(0,0,0)); m1->SetPosition(Vector(10,0,0));
    d0->GetPhy()->SetMobility(m0); d1->GetPhy()->SetMobility(m1);
    d1->GetMac()->SetMcpsDataIndicationCallback(MakeCallback(&Rx));
    uint32_t payload = psdu - 11; // MAC header (short addr, PAN compression) + FCS = 11 B
    for (uint32_t k = 0; k < N; k++) {
      McpsDataRequestParams p; p.m_dstPanId = 0; p.m_srcAddrMode = SHORT_ADDR; p.m_dstAddrMode = SHORT_ADDR;
      p.m_dstAddr = Mac16Address("00:02"); p.m_msduHandle = 0; p.m_txOptions = TX_OPTION_NONE;
      Ptr<Packet> pkt = Create<Packet>(payload);
      Simulator::Schedule(Seconds(0.01 * (k + 1)), &LrWpanMac::McpsDataRequest, d0->GetMac(), p, pkt);
    }
    Simulator::Run(); Simulator::Destroy();
    std::cout << L << "," << double(g_rx) / N << std::endl;
  }
}
