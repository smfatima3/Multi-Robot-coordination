using System;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Collections.Generic;
using System.Globalization;
using RAWSimO.Core;
using RAWSimO.Core.Bots;
using RAWSimO.Core.Configurations;
using RAWSimO.Core.Control;
using RAWSimO.Core.Control.Defaults.OrderBatching;
using RAWSimO.Core.Elements;
using RAWSimO.Core.Generator;
using RAWSimO.Core.Items;
using RAWSimO.Core.IO;
using RAWSimO.Core.Management;
using RAWSimO.Core.Randomization;
using RAWSimO.Core.Waypoints;
using static RAWSimO.Core.Control.RepositioningManager;

public class Assignments : BotManager {
    public Assignments(Instance x) : base(x) {}
    protected override void GetNextTask(Bot bot) {
        if(DoParkPodTask(bot)) return;
        var req = Instance.ResourceManager.AvailableAndAssignedExtractRequests
            .Where(r=>Trial.Jobs[r.Item.ID].carrier==bot.ID)
            .OrderBy(r=>r.Item.ID).FirstOrDefault();
        if(req!=null){
            var job=Trial.Jobs[req.Item.ID];
            EnqueueExtract(bot,req.Station,job.pods[job.truth],new List<ExtractRequest>{req});
        } else DoRestTask(bot,PrefRestLocationForBot.Nearest);
    }
    public override void Update(double a,double b){}
    public override void SignalCurrentTime(double t){}
    public override double GetNextEventTime(double t) => double.PositiveInfinity;
}
public class Job {
    public Pod[] pods;
    public int id,carrier,sender,truth,cue,scan,packet,decision,release,due;
    public int dispatch=-1, pickup=-1, service=-1, completed=-1, station=-1;
    public int attempts,firstVisit=-1,arrival=-1;
    public int[] Record() => new[]{id,carrier,sender,pods[0].ID,pods[1].ID,truth,cue,scan,packet,decision,release,due,dispatch,pickup,service,completed,station,attempts,firstVisit,arrival};
}
public class Trial {
    public static Job[] Jobs;
    static int Seed(int seed,string domain){
        var bytes=System.Security.Cryptography.SHA256.HashData(Encoding.UTF8.GetBytes($"E10/{seed}/{domain}"));
        return System.Buffers.Binary.BinaryPrimitives.ReadInt32LittleEndian(bytes) & 0x7fffffff;
    }
    public static bool Stock;
    static int Tick;
    static void Check(bool ok,string what){ if(!ok) throw new Exception(what); }
    // The receiver gets two symbols only. Position identities are public.
    public static int Decide(int cue,int message) => message<0?cue:message;
    public static Waypoint Visit(Bot b, ExtractTask task, Waypoint reserved){
        if(Stock) return reserved;
        Job j=Jobs[task.Requests.Single().Item.ID];
        Check(b.ID==j.carrier && reserved==j.pods[j.truth].Waypoint,"wrong carrier or location");
        if(j.dispatch<0) j.dispatch=Tick;
        j.attempts++;
        // No second transmission on a retry. Correct location after a failed inspection
        // follows by elimination between the only two possible addresses.
        var first=j.pods[j.decision].Waypoint;
        if(first==b.CurrentWaypoint && j.firstVisit<0) j.firstVisit=Tick;
        return first;
    }
    public static void Reached(Bot b){
        if(Stock || !(b.CurrentTask is ExtractTask task) || task.Requests.Count!=1) return;
        Job j=Jobs[task.Requests[0].Item.ID];
        if(j.firstVisit<0 && b.CurrentWaypoint==j.pods[j.decision].Waypoint) j.firstVisit=Tick;
        if(j.arrival<0 && b.CurrentWaypoint==task.OutputStation.Waypoint) j.arrival=Tick;
    }
    static string Manifest(int n,int gap){
        var xml=new StringBuilder("<OrderList Type=\"SimpleItem\"><ItemDescriptions>");
        for(int i=0;i<2*n;i++)xml.Append($"<ItemDescription ID=\"{i}\" Type=\"SimpleItem\" Weight=\"1\"/>");
        xml.Append("</ItemDescriptions><ItemBundles/><Orders>");
        for(int i=0;i<2*n;i++)xml.Append($"<Order TimeStamp=\"{(i/n)*gap}\"><Positions><Position ItemDescriptionID=\"{i}\" Count=\"1\"/></Positions></Order>");
        return xml.Append("</Orders></OrderList>").ToString();
    }
    static int Encode(int code,double keep,double alt) {
        if(keep<Math.Exp(2)/(Math.Exp(2)+2))return code;
        return new[]{-1,0,1}.Where(x=>x!=code).ElementAt(alt<.5?0:1);
    }
    static int Q(double x) => (int)Math.Round(x*100);
    static int[] Point(Bot b)=>new[]{b.ID,Q(b.X),Q(b.Y),b.Pod==null?-1:b.Pod.ID};
    static object Shift(int seed,int n,string mode,int local,int peer,int gap,int slack,int end,bool full){
        Stock=mode=="stock";
        string orderFile=Path.GetFullPath($"orders-{n}-{gap}.xml");
        if(!File.Exists(orderFile)) File.WriteAllText(orderFile,Manifest(n,gap));
        Check(File.ReadAllText(orderFile)==Manifest(n,gap),"order source");
        var layout=new LayoutConfiguration{Seed=Seed(seed,"layout"),BotCount=n,OStationCapacity=n,
             NrHorizontalAisles=8,NrVerticalAisles=6,NPickStationEast=4,NReplenishmentStationWest=4};
        var setting=new SettingConfiguration{Seed=Seed(seed,"engine"),UseAcceleration=true,UseTurnDelay=true,
            QueueHandlingEnabled=true,SimulationDuration=end,LogAction=_=>{}};
        var inv=setting.InventoryConfiguration;
        inv.InitialInventory=0; inv.OrderMode=OrderMode.Fixed;
        inv.FixedInventoryConfiguration=new FixedInventoryConfiguration{OrderFile=orderFile};
        var cc=new ControlConfiguration();
        cc.OrderBatchingConfig=new DefaultOrderBatchingConfiguration{
            OrderSelectionRule=DefaultOrderSelection.FCFS,StationSelectionRule=DefaultOutputStationSelection.LeastBusy};
        cc.PathPlanningConfig.RuntimeLimitPerAgent=60;
        cc.PathPlanningConfig.RunTimeLimitOverall=600;
        var x=InstanceGenerator.GenerateLayout(layout,setting,cc,_=>{});
        x.Randomizer=new RandomizerSimple(setting.Seed);
        var bots=x.Bots.OrderBy(b=>b.ID).ToArray();
        var pairs=new Random(Seed(seed,"pairs"));
        var rng=new Random(Seed(seed,"labels"));
        var coins=new Random(Seed(seed,"radio"));
        var pods=x.Pods.OrderBy(p=>p.ID).OrderBy(p=>pairs.Next()).ToArray();
        Check(pods.Length>=4*n && bots.Length==n && x.OrderList.Orders.Count==2*n,"bad dimensions");
        var pos=pods.OrderBy(p=>p.ID).Select(p=>new[]{p.ID,Q(p.X),Q(p.Y)}).ToArray();
        var stations=x.OutputStations.Select(st=>new[]{st.ID,Q(st.X),Q(st.Y)}).ToArray();
        var ledger=new Dictionary<Order,int>();
        Jobs=new Job[2*n];
        for(int i=0;i<2*n;i++){
            var order=x.OrderList.Orders[i];
            var item=order.Positions.Single().Key;
            var j=Jobs[i]=new Job{id=i,carrier=bots[i%n].ID,sender=bots[(i+1)%n].ID,
                pods=new[]{pods[2*i],pods[2*i+1]},release=(i/n)*gap,due=(i/n)*gap+slack};
            Check(item.ID==i && order.TimeStamp==j.release && j.due<=end,"ledger");
            order.DueTime=j.due;
            ledger[order]=i;
            j.truth=rng.Next(2);
            j.cue=rng.NextDouble()<local/100.0?j.truth:1-j.truth;
            j.scan=rng.NextDouble()<peer/100.0?j.truth:-1;
            int rr=Encode(j.scan,coins.NextDouble(),coins.NextDouble());
            j.packet=mode=="private"?rr:mode=="clean"?j.scan:-1;
            j.decision=Decide(j.cue,j.packet);
            var stock=j.pods[j.truth]; var pack=x.CreateItemBundle(item,1);
            Check(stock.Add(pack),"stock"); x.NotifyInitialBundleStored(pack,stock);
        }
        int collisions=0;
        x.Collision+=(b,tier)=>{collisions++;};
        x.PodPickup+=(pod,b)=>{
            var j=Jobs.SingleOrDefault(z=>z.pods[z.truth]==pod);
            if(j!=null && j.pickup<0){
                Check(Stock || j.firstVisit>=0,"skipped first visit");
                j.pickup=Tick;
            }
        };
        x.ItemPicked+=(p,b,st,it)=>{
            var j=Jobs[it.ID];
            Check(j.service<0 && j.pods[j.truth]==p && (Stock || j.carrier==b.ID),"station event mismatch");
            Check(Stock || j.arrival>=0,"skipped station");
            j.service=Tick; j.station=st.ID;
        };
        x.OrderCompleted+=(o,st)=>{
            var j=Jobs[ledger[o]];
            Check(j.service>=0 && j.completed<0 && st.ID==j.station,"completion mismatch");
            j.completed=Tick;
        };
        var frames=new List<int[][]>();
        frames.Add(bots.Select(Point).ToArray());
        x.StartExecutionTiming();
        for(Tick=1;Tick<=end;Tick++){
            x.Controller.Update(1);
            if(full||Tick<=100 && Tick%5==0)frames.Add(bots.Select(Point).ToArray());
        }
        x.StopExecutionTiming();
        Check(x.StatOverallOrdersHandled==Jobs.Count(j=>j.completed>=0),"native totals");
        return new {seed,n,mode,local,peer,gap,slack,end,pos,stations,collisions,
                    distance=Q(bots.Sum(b=>b.StatDistanceTraveled)),jobs=Jobs.Select(j=>j.Record()).ToArray(),frames};
    }
    public static void Main(string[] args){
        CultureInfo.CurrentCulture=CultureInfo.InvariantCulture;
        string line;
        while((line=Console.ReadLine())!=null){
            var a=line.Split(' ');
            int v(int i)=>int.Parse(a[i]);
            var state=Shift(v(0),v(1),a[2],v(3),v(4),v(5),v(6),v(7),v(8)==1);
            Console.WriteLine(JsonSerializer.Serialize(state));
        }
    }
}
