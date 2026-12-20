// ns-3 packet-level cross-validation scenario for the HPQTC simulator.
// IEEE 802.15.4 (lr-wpan: CSMA/CA, ACKs, retries, SINR-based reception) + 6LoWPAN (IPHC,
// RFC 4944 fragmentation and reassembly) + IPv6/UDP. The RPL tree, link losses, tiers and
// handshake parameters are read from a scenario file written by export_scenario.py; RPL
// itself is not simulated (the tree is fixed), and the radio is always on.
#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/internet-module.h"
#include "ns3/lr-wpan-module.h"
#include "ns3/sixlowpan-module.h"
#include "ns3/spectrum-module.h"
#include "ns3/propagation-module.h"
#include "ns3/mobility-module.h"
#include <fstream>
#include <iostream>
#include <map>
#include <vector>

using namespace ns3;

// ---------------------------------------------------------------- tag marking handshake bytes
class HsTag : public Tag
{
  public:
    uint32_t id = 0;
    static TypeId GetTypeId()
    {
        static TypeId tid = TypeId("HsTag").SetParent<Tag>().AddConstructor<HsTag>();
        return tid;
    }
    TypeId GetInstanceTypeId() const override { return GetTypeId(); }
    uint32_t GetSerializedSize() const override { return 4; }
    void Serialize(TagBuffer b) const override { b.WriteU32(id); }
    void Deserialize(TagBuffer b) override { id = b.ReadU32(); }
    void Print(std::ostream& os) const override { os << id; }
};

struct Hs
{
    uint32_t child, parent;
    double start;
    uint32_t size[5];
    double cpu[5]; // computation before sending message k (k = 2, 3, 4)
    bool rcv[5] = {false, false, false, false, false};
    bool done = false, ok = false;
    double lat = 0;
    uint32_t frames = 0, attempts = 0;
};

static uint32_t N;
static std::vector<int> parentOf;
static std::vector<Ptr<Socket>> dataSock, hsSock;
static std::vector<Ipv6Address> addr;
static std::vector<Hs> hss;
static double lambda, simEnd, dataStart, dataStop;
static Ptr<UniformRandomVariable> urv;
static Ptr<ExponentialRandomVariable> erv;
// data accounting
static std::vector<uint64_t> gen, dlv;
static std::vector<double> dsum;
static std::vector<uint64_t> hopTx; // data frames transmitted per node (incl. retries)
static std::vector<uint64_t> dataSent; // data packets handed to the stack per node (own + relayed)
static uint32_t seqCounter = 0;
static std::vector<uint64_t> macDrop, ipDrop, sixDrop;
static void MacDrop(uint32_t node, Ptr<const Packet> p) { HsTag t; if (!p->FindFirstMatchingByteTag(t)) macDrop[node]++; }
static void IpDrop(uint32_t node, const Ipv6Header& h, Ptr<const Packet> p, Ipv6L3Protocol::DropReason r, Ptr<Ipv6> ip, uint32_t ifc) { ipDrop[node]++; }
static void SixDrop(uint32_t node, SixLowPanNetDevice::DropReason r, Ptr<const Packet> p, Ptr<SixLowPanNetDevice> d, uint32_t ifc) { sixDrop[node]++; }

static const double REASM_TIMEOUT = 5.0, SINGLE_TIMEOUT = 1.0;
static const uint32_t MSG_RETRIES = 3;
static const uint32_t DATA_PAYLOAD = 78;

static void SendData(uint32_t from, uint32_t origin, uint32_t seq, double tgen)
{
    if (parentOf[from] < 0)
        return;
    uint8_t buf[DATA_PAYLOAD] = {0};
    buf[0] = 0xD0;
    std::memcpy(buf + 1, &origin, 4);
    std::memcpy(buf + 5, &seq, 4);
    std::memcpy(buf + 9, &tgen, 8);
    Ptr<Packet> p = Create<Packet>(buf, DATA_PAYLOAD);
    dataSent[from]++;
    dataSock[from]->SendTo(p, 0, Inet6SocketAddress(addr[parentOf[from]], 9));
}

static void Generate(uint32_t i)
{
    double now = Simulator::Now().GetSeconds();
    if (now >= dataStop)
        return;
    if (now >= dataStart)
    {
        gen[i]++;
        SendData(i, i, ++seqCounter, now);
    }
    Simulator::Schedule(Seconds(erv->GetValue(1.0 / lambda, 0)), &Generate, i);
}

static void DataRecv(Ptr<Socket> s)
{
    Ptr<Packet> p;
    Address from;
    uint32_t me = s->GetNode()->GetId();
    while ((p = s->RecvFrom(from)))
    {
        uint8_t buf[DATA_PAYLOAD];
        if (p->GetSize() != DATA_PAYLOAD)
            continue;
        p->CopyData(buf, DATA_PAYLOAD);
        uint32_t origin, seq;
        double tgen;
        std::memcpy(&origin, buf + 1, 4);
        std::memcpy(&seq, buf + 5, 4);
        std::memcpy(&tgen, buf + 9, 8);
        if (me == 0)
        {
            dlv[origin]++;
            dsum[origin] += Simulator::Now().GetSeconds() - tgen;
        }
        else
            SendData(me, origin, seq, tgen);
    }
}

// ---------------------------------------------------------------- handshake
static void SendMsg(uint32_t h, uint32_t k, uint32_t attempt);

static void CheckMsg(uint32_t h, uint32_t k, uint32_t attempt)
{
    Hs& x = hss[h];
    if (x.done || x.rcv[k])
        return;
    if (attempt + 1 < MSG_RETRIES)
        SendMsg(h, k, attempt + 1);
    else
    {
        x.done = true;
        x.ok = false;
        x.lat = Simulator::Now().GetSeconds() - x.start;
    }
}

static void SendMsg(uint32_t h, uint32_t k, uint32_t attempt)
{
    Hs& x = hss[h];
    if (x.done)
        return;
    bool fromChild = (k % 2 == 0);
    uint32_t s = fromChild ? x.child : x.parent;
    uint32_t r = fromChild ? x.parent : x.child;
    std::vector<uint8_t> buf(x.size[k], 0);
    buf[0] = 0xA0 + k;
    std::memcpy(buf.data() + 1, &h, 4);
    Ptr<Packet> p = Create<Packet>(buf.data(), buf.size());
    HsTag tag;
    tag.id = h;
    p->AddByteTag(tag);
    x.attempts++;
    hsSock[s]->SendTo(p, 0, Inet6SocketAddress(addr[r], 10));
    double to = (x.size[k] > 100) ? REASM_TIMEOUT : SINGLE_TIMEOUT;
    Simulator::Schedule(Seconds(to), &CheckMsg, h, k, attempt);
}

static void HsRecv(Ptr<Socket> s)
{
    Ptr<Packet> p;
    Address from;
    while ((p = s->RecvFrom(from)))
    {
        uint8_t hdr[5];
        if (p->GetSize() < 5)
            continue;
        p->CopyData(hdr, 5);
        uint32_t k = hdr[0] - 0xA0, h;
        std::memcpy(&h, hdr + 1, 4);
        if (h >= hss.size() || k > 4)
            continue;
        Hs& x = hss[h];
        if (x.done || x.rcv[k])
            continue;
        x.rcv[k] = true;
        if (k == 4)
        {
            x.done = true;
            x.ok = true;
            x.lat = Simulator::Now().GetSeconds() - x.start;
        }
        else
            Simulator::Schedule(Seconds(x.cpu[k + 1]), &SendMsg, h, k + 1, 0u);
    }
}

static std::map<uint32_t, uint64_t> szData, szHs;
static void PhyTx(uint32_t node, Ptr<const Packet> p)
{
    HsTag t;
    if (p->FindFirstMatchingByteTag(t))
    {
        if (t.id < hss.size())
            hss[t.id].frames++;
        szHs[p->GetSize()]++;
    }
    else
    {
        szData[p->GetSize()]++;
        static int dbg = 0;
        if ((p->GetSize() == 49 || p->GetSize() == 34 || p->GetSize() == 55) && dbg < 0 && Simulator::Now().GetSeconds() > 100)
        {
            dbg++;
            std::cerr << "t=" << Simulator::Now().GetSeconds() << " node " << node << " size " << p->GetSize() << " : ";
            p->Print(std::cerr);
            std::cerr << std::endl;
        }
        if (p->GetSize() > 60) // data frame (ACKs are 5 B)
            hopTx[node]++;
    }
}

int main(int argc, char** argv)
{
    std::string scen = "scenario.txt", out = "out";
    double sens = -110.0;
    uint32_t seed = 1, queue = 30;
    CommandLine cmd;
    cmd.AddValue("scen", "scenario file", scen);
    cmd.AddValue("out", "output prefix", out);
    cmd.AddValue("sens", "rx sensitivity (dBm)", sens);
    cmd.AddValue("seed", "RNG run", seed);
    cmd.AddValue("queue", "MAC tx queue size", queue);
    cmd.Parse(argc, argv);
    RngSeedManager::SetSeed(12345);
    RngSeedManager::SetRun(seed);
    Config::SetDefault("ns3::Icmpv6L4Protocol::DAD", BooleanValue(false));
    // the neighbour cache is pre-populated; suppress NUD probes and router solicitations so that
    // only handshake and data frames load the channel, as in the HPQTC simulator
    Config::SetDefault("ns3::Icmpv6L4Protocol::ReachableTime", TimeValue(Seconds(1e6)));
    Config::SetDefaultFailSafe("ns3::Icmpv6L4Protocol::RsMaxRetransmissionCount", UintegerValue(1));
    Config::SetDefault("ns3::SixLowPanNetDevice::FragmentExpirationTimeout", TimeValue(Seconds(REASM_TIMEOUT)));

    std::ifstream f(scen);
    uint32_t nh;
    f >> N >> lambda >> simEnd >> dataStart >> dataStop >> nh;
    parentOf.resize(N);
    std::vector<double> px(N), py(N);
    for (uint32_t i = 0; i < N; i++)
        f >> parentOf[i] >> px[i] >> py[i];
    NodeContainer nodes;
    nodes.Create(N);
    MobilityHelper mh;
    Ptr<ListPositionAllocator> pa = CreateObject<ListPositionAllocator>();
    for (uint32_t i = 0; i < N; i++)
        pa->Add(Vector(px[i], py[i], 0));
    mh.SetPositionAllocator(pa);
    mh.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    mh.Install(nodes);

    Ptr<SingleModelSpectrumChannel> ch = CreateObject<SingleModelSpectrumChannel>();
    Ptr<MatrixPropagationLossModel> ml = CreateObject<MatrixPropagationLossModel>();
    ml->SetDefaultLoss(250.0);
    for (uint32_t i = 0; i < N; i++)
        for (uint32_t j = i + 1; j < N; j++)
        {
            double L;
            f >> L;
            ml->SetLoss(nodes.Get(i)->GetObject<MobilityModel>(), nodes.Get(j)->GetObject<MobilityModel>(), L, true);
        }
    ch->AddPropagationLossModel(ml);
    ch->SetPropagationDelayModel(CreateObject<ConstantSpeedPropagationDelayModel>());

    LrWpanHelper lr;
    lr.SetChannel(ch);
    NetDeviceContainer lrDevs = lr.Install(nodes);
    lr.CreateAssociatedPan(lrDevs, 0);
    for (uint32_t i = 0; i < N; i++)
    {
        Ptr<lrwpan::LrWpanNetDevice> d = DynamicCast<lrwpan::LrWpanNetDevice>(lrDevs.Get(i));
        d->GetPhy()->SetRxSensitivity(sens);
        bool okq = d->GetMac()->SetAttributeFailSafe("MaxTxQueueSize", UintegerValue(queue));
        if (i == 0)
            std::cerr << "MaxTxQueueSize set: " << okq << std::endl;
        d->GetPhy()->TraceConnectWithoutContext("PhyTxBegin", MakeBoundCallback(&PhyTx, i));
    }
    InternetStackHelper inet;
    inet.SetIpv4StackInstall(false);
    inet.Install(nodes);
    SixLowPanHelper six;
    NetDeviceContainer sixDevs = six.Install(lrDevs);
    six.AddContext(sixDevs, 0, Ipv6Prefix("2001:db8::", 64), Seconds(1e6));
    Ipv6AddressHelper ip6;
    ip6.SetBase(Ipv6Address("2001:db8::"), Ipv6Prefix(64));
    Ipv6InterfaceContainer ifs = ip6.Assign(sixDevs);
    for (uint32_t i = 0; i < N; i++)
        addr.push_back(ifs.GetAddress(i, 1));
    NeighborCacheHelper nch;
    nch.PopulateNeighborCache();

    urv = CreateObject<UniformRandomVariable>();
    erv = CreateObject<ExponentialRandomVariable>();
    gen.assign(N, 0);
    dlv.assign(N, 0);
    dsum.assign(N, 0);
    hopTx.assign(N, 0);
    dataSent.assign(N, 0);
    macDrop.assign(N, 0); ipDrop.assign(N, 0); sixDrop.assign(N, 0);
    for (uint32_t i = 0; i < N; i++)
    {
        Ptr<lrwpan::LrWpanNetDevice> d = DynamicCast<lrwpan::LrWpanNetDevice>(lrDevs.Get(i));
        d->GetMac()->TraceConnectWithoutContext("MacTxDrop", MakeBoundCallback(&MacDrop, i));
        nodes.Get(i)->GetObject<Ipv6L3Protocol>()->TraceConnectWithoutContext("Drop", MakeBoundCallback(&IpDrop, i));
        DynamicCast<SixLowPanNetDevice>(sixDevs.Get(i))->TraceConnectWithoutContext("Drop", MakeBoundCallback(&SixDrop, i));
    }
    TypeId udp = UdpSocketFactory::GetTypeId();
    for (uint32_t i = 0; i < N; i++)
    {
        Ptr<Socket> ds = Socket::CreateSocket(nodes.Get(i), udp);
        ds->Bind(Inet6SocketAddress(Ipv6Address::GetAny(), 9));
        ds->SetRecvCallback(MakeCallback(&DataRecv));
        dataSock.push_back(ds);
        Ptr<Socket> hs = Socket::CreateSocket(nodes.Get(i), udp);
        hs->Bind(Inet6SocketAddress(Ipv6Address::GetAny(), 10));
        hs->SetRecvCallback(MakeCallback(&HsRecv));
        hsSock.push_back(hs);
        if (i > 0 && parentOf[i] >= 0 && lambda > 0)
            Simulator::Schedule(Seconds(1.0 + urv->GetValue(0, 10)), &Generate, i);
    }
    hss.resize(nh);
    for (uint32_t h = 0; h < nh; h++)
    {
        Hs& x = hss[h];
        f >> x.child >> x.parent >> x.start;
        for (int k = 0; k < 5; k++)
            f >> x.size[k];
        for (int k = 0; k < 5; k++)
            f >> x.cpu[k];
        Simulator::Schedule(Seconds(x.start), &SendMsg, h, 0u, 0u);
    }
    Simulator::Stop(Seconds(simEnd));
    Simulator::Run();

    std::ofstream oh(out + "_hs.csv");
    oh << "h,child,parent,start,ok,done,lat,frames,attempts\n";
    for (uint32_t h = 0; h < nh; h++)
    {
        Hs& x = hss[h];
        oh << h << "," << x.child << "," << x.parent << "," << x.start << "," << x.ok << "," << x.done << ","
           << x.lat << "," << x.frames << "," << x.attempts << "\n";
    }
    std::ofstream od(out + "_data.csv");
    od << "node,parent,gen,dlv,dsum,datatx,macdrop,ipdrop,sixdrop,sent\n";
    for (uint32_t i = 0; i < N; i++)
        od << i << "," << parentOf[i] << "," << gen[i] << "," << dlv[i] << "," << dsum[i] << "," << hopTx[i] << "," << macDrop[i] << "," << ipDrop[i] << "," << sixDrop[i] << "," << dataSent[i] << "\n";
    std::ofstream os(out + "_sizes.csv");
    os << "kind,size,count\n";
    for (auto& kv : szData) os << "data," << kv.first << "," << kv.second << "\n";
    for (auto& kv : szHs) os << "hs," << kv.first << "," << kv.second << "\n";
    Simulator::Destroy();
    return 0;
}
